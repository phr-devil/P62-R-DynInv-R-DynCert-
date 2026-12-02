# P62 KNOWLEDGE.md

## 1. 工程与证据审计铁律
1. **求解与验证物理隔离**：
   - `r_dyn_inv_solver.py` / `direct_prony_inverse.py` / `run_stage1_real_audit.py` ↔ `verify_dyn_inv.py` / `verify_stage1_real_audit.py`（零互相导入）。
   - `run_stage1_fem_3d.py` ↔ `verify_stage1_fem_3d.py`（独立重建 3D Hex8 网格、刚度与高斯积分应力重算）。
2. **先对表、后冲锋**：`STD-S0-A01 / B01` 阈值锁定 `< 1e-12`，未获 62-T 数值前保持 `PENDING_62T_VALUES`。
3. **未知初值与三方对比纪律**：严禁假设 $z_0 = 0$；统一对比黑盒 AI (`LSTM`, `1D-CNN`)、白盒直接逆滤波器 (`DirectPronyInverse`) 与认证反演 (`R-DynInv`)。
4. **小样本统计纪律**：全部汇总同时输出独立轨迹级覆盖率（含精确 Clopper-Pearson 95% CI）、帧级带内占比与 `ABSTAIN` 触发率。

## 2. Stage 1 关键技术排雷与物理发现
- **HiGHS `scipy 1.18.1` 长双对角状态空间链 Presolve Bug**：对长序列（如 Empa 654 步）稀疏状态空间 LP，`presolve=True` 会触发 `HiGHS Status 0: Not Set`；通过精确裁剪零权重 Prony 模态（`_filter_active_modes`）并在 `_solve_lp_highs` 中添加 `presolve=False` 回退，可毫秒级收敛至精确最优 `Status 7: Optimal`。
- **3D 粘弹性连续介质 FEM 核心对比**：在 `test_ood_preload`（非零初始预压 + 活跃内部偏应力 $q_m(0) \neq 0$）上，假设 $z_0=0$ 的白盒 `DirectPronyInverse` 轨迹覆盖率暴跌至 `0/2`（帧级 `20.0%`，`PtMaxErr = 1.6055 N`），而联合求解未知 $z_0$ 的 `R-DynInv` 保持 **`10/10 (100.0%, CP95=[69.15%, 100.00%])` 零外含违例**（`MaxViol = 0.00e+00 N`，`PtMaxErr = 0.0026 N`，均值带宽 `0.0834 N`）。
- **3 个真实数据集诚实审计结论**：
  - `soft_inductive_tactile` (`test_ood_all`, M=8)：`R-DynInv` 实现 `8/8 (100.0%, CP95=[63.06, 100.0], FrameIn=100.0%, MaxViol=0.0)`，显著优于 `LSTM (0/8)`、`1D-CNN (0/8)` 与 `DirectPronyInverse (4/8，20×快阶跃 0/3)`。
  - `empa_piezoresistive_elastomer` (`test_ood_hold_relaxation`, M=5)：`R-DynInv` 实现 `5/5 (100.0%, CP95=[47.82, 100.0])` vs 其余三基线全部 `0/5`；诚实记录因单通道碳弹性体强非线性导致线性 Prony 标定残差偏大（`0.343`），`R-DynInv` 外含带诚实扩张至物理域边界（`1.4395 MPa`）而不输出虚假窄带。
  - `remodel_opto_tactile`：在 `test_ood_variable_rate (M=3)` 上 `R-DynInv` 对 3×/15× 超速轨迹自动触发 `ABSTAIN (2/3)`、认证 `1/1`，实现 `3/3 (100.0%)` 零虚假认证（其余三基线仅 `1/3`）；在未见触点 `taxel-17 (M=6)` 上，因 2 通道棋盘投影发生共模空间偏置（`rho=0.76–0.89 < 1.0`），四方法均 `0/6`，明确指示 Stage 2 需在原始 25 维阵列上引入空间子空间残差守卫。
