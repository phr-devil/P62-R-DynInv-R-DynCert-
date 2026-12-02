# P62 Paper Blueprint & Main-Figure Design Guide (`01_PAPER_BLUEPRINT.md`)

> **Target Readers**: Co-authors and writing assistants preparing the P62 manuscript.  
> **Companion Docs**: Read in order `01_PAPER_BLUEPRINT.md` -> `02_THEORY_AND_PROOFS.md` -> `03_ALGORITHMS_AND_BENCHMARKS.md` -> `04_DATA_AND_BOUNDARIES.md`.

---

## 1. Core Positioning & Three Manuscript Contributions

**Working Title Direction**: *Fundamental Identifiability Limits and Certified Dynamic Inversion for Viscoelastic and Hysteretic Soft Force Sensors*

### Contribution 1 — Fundamental Identifiability Limits Under Memory, Noise, and Saturation
- Establishes exact finite-horizon trajectory identifiability bounds for linear viscoelastic (Prony/Boltzmann) and hysteretic (Preisach / play-deadzone) soft sensors under bounded readout noise $\delta$, unknown constant baseline bias $b_0 \in [-B_0, B_0]$, decaying Maxwell internal state $s(0) \in [-Y_0, Y_0]$, multiplicative calibration error $\rho$, and one-sided hard saturation $\phi(u) = \min(u, S)$.
- Characterizes **Preisach Wipe-out** erasure of prior loading history and the resulting $O(\sqrt{\delta})$ degradation scaling when local extrema erase internal relay states.

### Contribution 2 — Timescale Heterogeneity & Reverse-Creep Differential Co-Design (`Visco-CoDesign`)
- Proves that homogeneous multi-channel arrays cannot break memory-induced ambiguity under a fixed total modulus budget $\sum_i (G_{i,\infty} + \sum_k |G_{i,k}|) \le B_G$.
- Derives the analytic critical readout noise threshold $\delta_{\text{crit}} = \frac{1}{2} G_{\text{eff}}^{(\max)} \epsilon_{\text{req}}$ (Theorem T3.2), the logarithmic heterogeneous channel ladder $N_{\min}$, the log-uniform optimal relaxation spectrum $\tau_k^* = \tau_{\min}(\tau_{\max}/\tau_{\min})^{(k-1)/(K-1)}$ (Theorem 1.1), and demonstrates strict Minimax worst-case collision diameter compression using heterogeneous and signed reverse-creep differential channels.

### Contribution 3 — Certified Dynamic Inversion (`R-DynInv`) & $O(K^2)$ Global Collision Certification (`R-DynCert`)
- **`R-DynInv`**: Observation-level banded HiGHS LP set inverter with exact piecewise-linear Boltzmann kernel, unknown initial memory $(b_0, s(0))$ joint estimation, Theorem 2.1/T5.2 augmented uncertainty tube $\Delta_{\text{cal}}(\rho, n)$, hard-saturation active-set relaxation, and explicit **`ABSTAIN`** certification (polytope infeasibility, width threshold, and multi-channel spatial subspace guard).
- **`R-DynCert`**: System-level tri-state global dynamic collision certifier (`SEPARATED` / `COLLISION` with raw-forward verified witness pair / `UNRESOLVED`), featuring Theorem T5.1 **$O(K^2)$ monotone hard-saturation branch compression** (losslessly replacing naive $2^K \times 2^K$ enumeration) and Theorem T4.2 series viscoelastic-hysteresis deadzone $\mathcal{H}[\mathcal{V}[p]]$ certification.

---

## 2. Literature Differentiation & Anti-Collision Matrix

| Adjacent Literature Stream | Typical Paradigm & Limitation | P62 Differentiation (Why We Do Not Collide) |
| :--- | :--- | :--- |
| **1. Low-Hysteresis Soft Materials** (elastomer chemistry, ionic gels, micro-structuring) | Minimizes quasi-static hysteresis loop area at fixed loading rate; cannot eliminate dynamic relaxation drift during arbitrary hold/step/preload histories. | P62 treats relaxation and hysteresis as *unavoidable physics* and proves **fundamental trajectory-level identifiability limits** + **timescale-heterogeneous co-design** (`Visco-CoDesign`) that turns differential relaxation into an information channel. |
| **2. Classical White-Box Inverse Filters** (direct Prony deconvolution, Kalman/Tikhonov filters) | Produces point estimates assuming zero initial memory ($s(0)=0$); amplifies high-frequency noise, drifts under 60 s hold relaxation, and emits no safety certificate or `ABSTAIN` flag. | P62 replaces fragile point inversion with **exact banded LP outer-enclosure certification** (`R-DynInv`) that jointly bounds unknown $(b_0, s(0))$, achieves **0 violations across 4,009 non-abstained real frames**, and is **3.0× tighter** than Tikhonov Direct Inverse on `soft_inductive` (`10.43 N` vs `31.07 N`). |
| **3. Black-Box Sequence AI** (causal LSTM, 1D-CNN, Transformers for tactile force) | High accuracy on in-distribution constant-rate cycles, but collapses silently on OOD fast steps, long holds, preload shifts, and unseen contact locations (`0/8` on `soft_inductive` OOD, `0/5` on `empa` OOD). | P62 provides **provable worst-case enclosures** and **honest `ABSTAIN`** under OOD/nonlinearity rather than overconfident point predictions, while keeping black-box LSTM/1D-CNN as frozen zero-leakage baselines on identical splits. |
| **4. Piezoelectric / SMA Actuator Inverse Control** (Prandtl-Ishlinskii / Preisach feedforward) | Solves *open-loop tracking control* where the controller chooses the input voltage to cancel actuator hysteresis; initial state is resettable by the controller. | P62 solves the *passive sensing inverse problem* under unknown external loading, blind-start internal memory, and hard sensor saturation — establishing **system-level collision certification** (`R-DynCert`) rather than feedforward tracking. |

---

## 3. Main Figure Design Plan (Fig. 1 – Fig. 6)

Every quantitative panel below maps directly to frozen, SHA256-verified files in `runs/`.

### **Fig. 1 — Problem Formulation & Identifiability Breakdown (Conceptual + Toy Witness)**
- **Purpose**: Illustrate how two distinct load histories $p_1(t), p_2(t)$ produce indistinguishable sensor outputs under (a) unknown bias/initial memory (`STD-S0-A01-Bias/Decay`), (b) Preisach Wipe-out (`STD-S1-B01`), and (c) hard saturation (`STD-T5-A01`).
- **Data Source**:
  - `runs/phase2_algo_and_showdown/master_benchmark_table.csv` (rows: `STD-S0-A01-Bias`, `STD-S0-A01-Decay`, `STD-S1-B01`, `STD-T5-A01`; columns: `exact_rational`, `computed_float`, `abs_error`).
  - Witness trajectories can be regenerated deterministically via `python src/verify_master_benchmarks.py`.

### **Fig. 2 — 11 Frozen Theory Benchmarks Gate (`14/14 PASS`, `< 1e-12`) & $O(K^2)$ Compression**
- **Purpose**: Log-scale absolute error bar chart across all 14 checks proving machine-precision alignment (`max_abs_error = 3.331e-16` vs locked `1e-12` gate), paired with a complexity panel showing Theorem T5.1 $O(K^2)$ branch count (`25` branches at $K=4$) vs naive $2^K \times 2^K$ (`256` branches) achieving identical optimum `67/8 = 8.375`.
- **Data Source**:
  - `runs/phase2_algo_and_showdown/master_benchmark_table.csv` (columns: `benchmark_id`, `subcase`, `abs_error`, `tol`, `indep_forward_residual`, `status`).
  - `runs/phase2_algo_and_showdown/master_benchmark_verification.json` (fields: `max_abs_error`, `n_passed`, `n_checks_total`, `elapsed_sec`).

### **Fig. 3 — Co-Design & Modulus-Budget Risk Compression (`Visco-CoDesign`)**
- **Purpose**: Show worst-case collision diameter compression from homogeneous to heterogeneous / reverse-creep differential arrays under identical modulus budget:
  - `STD-S1-A01`: `1/10 = 0.100` (Homo) -> `1/15 = 0.0667` (Hetero reverse-creep, 33.3% reduction).
  - `STD-T2-A01`: `1/5 = 0.200` (Equal 2:2) -> `2/15 = 0.1333` (Concentrated 3:1, 33.3% reduction).
  - `STD-T3-A01`: `7/16 = 0.4375` (Homo single-relaxation with $Y_0=0.5$) -> `1/5 = 0.200` (Hetero dual-channel, 54.3% reduction).
- **Data Source**:
  - `runs/phase2_algo_and_showdown/master_benchmark_table.csv` (rows: `STD-S1-A01-Homo`, `STD-S1-A01-Hetero`, `STD-T2-A01`, `STD-T3-A01`; columns: `exact_float`, `computed_float`).
  - Parametric sweep curves reproducible via `src/visco_codesign.py` (`optimize_modulus_budget_codesign`).

### **Fig. 4 — 3D Continuum Viscoelastic FEM Validation (`640/640` Frames, Zero Violations)**
- **Purpose**: Validate `R-DynInv` on a full 3D Hex8 viscoelastic continuum finite-element sensor across `test_id`, `test_ood_variable_rate`, `test_ood_hold_relaxation`, and `test_ood_preload_history` (nonzero initial internal stress $q_m(0) \neq 0$).
- **Data Source**:
  - `runs/stage1_prep/fem_enclosure_summary.csv` (columns: `split`, `traj_covered_count`, `traj_coverage_wilson95_ci`, `total_eval_frames`, `total_violation_frames`, `worst_max_enclosure_violation`, `mean_enclosure_width`, `mean_traj_point_rmse`).
  - `runs/stage1_prep/fem_enclosure_verification.json` (per-trajectory equilibrium residuals and enclosure metrics).

### **Fig. 5 — Real-Data Three-Way Showdown: Trajectory Coverage (Wilson 95% CI) & Interval Width**
- **Purpose**: Side-by-side comparison of `lstm`, `cnn1d`, `reg_direct_prony_inv`, and `r_dyn_inv` on `test_id` and `test_ood_all` across all 3 public datasets (`remodel_opto_tactile`, `empa_piezoresistive_elastomer`, `soft_inductive_tactile`).
  - Panel A: Trajectory-level safe coverage with Wilson 95% CI error bars (`traj_cov_pct`, `wilson95_lo_pct`, `wilson95_hi_pct`).
  - Panel B: Maximum violation on valid frames (`max_valid_violation`) vs mean certified width (`mean_interval_width`), highlighting the **3.0× tighter width** on `soft_inductive` (`10.43 N` vs `31.07 N`) with **0 violations**.
- **Data Source**:
  - `runs/phase2_algo_and_showdown/real_data_showdown_summary.csv` (columns: `dataset`, `method`, `split`, `traj_cov_k_of_n`, `traj_cov_pct`, `wilson95_lo_pct`, `wilson95_hi_pct`, `frame_inband_pct`, `frame_abstain_pct`, `post_abstain_valid_frame_cov_pct`, `max_valid_violation`, `mean_interval_width`).

### **Fig. 6 — Honest `ABSTAIN` Diagnostics & Physical Failure Modes**
- **Purpose**: Demonstrate *when and why* `R-DynInv` abstains instead of emitting silent false certificates:
  - Panel A (`remodel_opto_tactile`): 25-ch spatial PCA subspace guard catches `6/6` unseen `taxel-17` contacts and `2/3` ultrafast variable-rate OOD trajectories (`frame_abstain_pct = 46.37%` on `test_ood_all`, `post_abstain_valid_frame_cov_pct = 100.0%`, `max_valid_violation = 0.0`).
  - Panel B (`empa_piezoresistive_elastomer`): Strong static nonlinearity inflates linear Prony calibration residual (`delta_cal = 0.428 MPa`), causing `R-DynInv` to trigger `100%` width `ABSTAIN` (`width/FS > 0.85`), whereas `lstm`, `cnn1d`, and `reg_direct_prony_inv` all fail silently (`0/5` on 60 s hold relaxation).
- **Data Source**:
  - `runs/phase2_algo_and_showdown/real_data_per_trajectory_audit.csv` (columns: `dataset`, `method`, `trajectory_id`, `split`, `abstained_traj`, `frame_abstain_pct`, `valid_frame_cov_pct`, `max_valid_violation`, `mean_width`).
  - `runs/phase2_algo_and_showdown/real_data_independent_verification.json` (fields: `leakage_audits`, `r_dyn_inv_global_audit`).
