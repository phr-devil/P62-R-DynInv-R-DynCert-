# P62 Core Algorithms & Master Benchmark Manual (`03_ALGORITHMS_AND_BENCHMARKS.md`)

> **Scope**: Exact mathematical interfaces, parameter conventions, `ABSTAIN` semantics, and `< 1e-12` benchmark verification for the three production modules in `src/`.  
> **Solver Backend**: `scipy.optimize.linprog(method="highs-ds", options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})` with automatic `presolve=False` fallback for long bidiagonal state-space chains.

---

## 1. Module 1 — `src/r_dyn_inv_solver.py` (`R-DynInv`)

Observation-level banded LP dynamic set inverter supporting both exact piecewise-linear Boltzmann integration (`solve_pwl_set_inversion_lp`) and sparse $O(N)$ state-space causal Prony inversion (`solve_r_dyn_inv_enclosure_lp`).

### 1.1 Exact Piecewise-Linear Boltzmann Kernel
For discrete step $\Delta t$ and Maxwell modes $(G_k, \tau_k)$:
$$\alpha_k = e^{-\Delta t / \tau_k}, \qquad \tilde{G}_k = \frac{G_k \tau_k}{\Delta t}(1 - \alpha_k)$$
$$s_k[n] = \alpha_k s_k[n-1] + \tilde{G}_k \big(p[n] - p[n-1]\big), \qquad u[n] = G_\infty p[n] + \sum_k s_k[n] + b_0$$

### 1.2 Key Functions & Interfaces
- **`compute_piecewise_linear_stiffness(G_k, tau_k, dt)`** -> `(G_tilde, alphas)`.
- **`validate_prony_positivity(G_inf, G_tilde, G_k=None, tol=1e-12)`**:
  - Automatically validates instantaneous discrete positive-definiteness $G_\infty + \sum_k \tilde{G}_k > 0$ and (when `G_k` is provided) static positive-definiteness $G_\infty + \sum_k G_k > 0$. Supports signed (positive / reverse-creep negative) modal weights.
- **`compute_calibration_envelope(rho, G_inf, G_tilde, alphas, H, V_max, dt, n_steps)`** (Theorem 2.1 & T5.2):
  $$\Delta_{\text{cal}}(\rho, n) = \rho \left[ |G_\infty| H + \sum_k |\tilde{G}_k| \min\!\left(2H,\, V_{\max}\Delta t \frac{1 - \alpha_k^n}{1 - \alpha_k}\right) \right]$$
- **`solve_pwl_set_inversion_lp(K, dt, channels, y_obs, delta, H, V_max, p_min, p0_fixed, k_start, rho, delta_rom, theta_abstain, full_scale, eval_steps, use_multiplicative_rho)`**:
  - **Inputs**: `channels` (list of dicts with `G_inf`, `G_tilde`, `alphas`, optional `B0`, `Y0` — pass `Y0=None` for unbounded coupled initial state at `k_start=0` — and optional hard saturation ceiling `S`), `y_obs` of shape `(C, K + 1 - k_start)`.
  - **Hard-Saturation Active-Set Mask**: Whenever $y_i[n] \ge S_i - \delta_{\text{total},i}[n]$, the two-sided tube $|u_i[n] - y_i[n]| \le \delta_{\text{total},i}[n]$ automatically relaxes to the one-sided lower bound $u_i[n] \ge S_i - \delta_{\text{total},i}[n]$.
  - **Outputs**: `feasible`, `abstained`, `abstain_frames`, `p_lb`, `p_ub`, `p_mid`, `diameters`, `saturated_mask`, `n_lp_solved`.
- **`solve_r_dyn_inv_enclosure_lp(...)`**:
  - Sparse $O(N)$ state-space HiGHS LP used on real datasets (with optional `causal_window=W` sound outer relaxation and `allow_abstain=True`).

### 1.3 Three-Layer Safe `ABSTAIN` Mechanism
1. **Polytope-Infeasibility `ABSTAIN`**: Triggered when the delta-weighted minimax residual ratio $\max_c (r_c / \delta_c) > 1.0 + 10^{-8}$ (observation lies outside the certified fidelity polytope).
2. **Interval-Width `ABSTAIN`**: Triggered per frame when $(p_{\max}[n] - p_{\min}[n]) / \text{FS} > \theta_{\text{abstain}}$ (default $\theta_{\text{abstain}} = 0.85$ in real-data showdown), refusing to report vacuous wide intervals as actionable force estimates.
3. **Spatial Subspace Residual Guard (Multi-Channel Arrays)**: For high-dimensional tactile arrays (e.g., 25-ch REMODEL), a rank-$r$ PCA subspace fitted strictly on `train` with threshold $1.25 \times \max_{\text{val}} \|x - P_{\text{sub}} x\|_2$ triggers trajectory-level `ABSTAIN` on out-of-subspace unseen contact locations.

---

## 2. Module 2 — `src/r_dyn_cert.py` (`R-DynCert`)

System-level global dynamic collision certifier with strict tri-state semantics:
- **`SEPARATED`** ($J \le 0$): Provably no dangerous collision on legal load set $\mathcal{P}$.
- **`COLLISION`** ($J > 0$): Returns a legal witness trajectory pair `(witness_p1, witness_p2)` independently checked through `_eval_raw_pwl_forward` (`witness_valid=True`).
- **`UNRESOLVED`**: Returned if any LP fails to reach optimal/infeasible status.

### Key Functions & Interfaces
- **`certify_linear_viscoelastic_collision(K, dt, channels, delta, H, V_max, Y0, B0, rho, eps_req, target_steps, ...)`**:
  - Exact multi-channel signed-Prony worst-case collision diameter $\max_{p_1, p_2 \in \mathcal{P}} (p_1[n] - p_2[n])$ under $|(1-\rho)(u_1[n] - u_2[n])| \le 2\delta$.
- **`certify_monotone_saturation_collision(K, dt, G_inf, G_tilde, alphas, S, delta, H, V_max, eps_req, p_cap)`** (Theorem T5.1):
  - Enumerates saturation entry-time pairs $(n_{\text{sat},1}, n_{\text{sat},2}) \in \{1,\dots,K+1\}^2$ ($O(K^2)$ branches) for monotone non-decreasing loading under $\phi(u) = \min(u, S)$.
- **`certify_monotone_saturation_naive_2k(...)`**:
  - Exhaustive $2^K \times 2^K$ binary saturation-mask enumerator used to prove lossless equivalence of Theorem T5.1 on small $K$.
- **`certify_fixed_ref_saturation_collision(p_ref, dt, G_inf, G_tilde, alphas, S, delta, p_cap, V_max, sat_steps_required)`**:
  - Constrained saturation-platform terminal deviation certifier.
- **`certify_series_visco_hysteresis_collision(K, dt, G_inf, G_tilde, alphas, w_d, k_h, delta, ...)`** (Theorem T4.2):
  - Certifies series viscoelastic-hysteresis $\mathcal{H}[\mathcal{V}[p]]$ with play deadzone half-width $w_d$ and gain $k_h$ via effective internal tolerance $\delta_{u,\text{eff}} = \frac{2\delta}{k_h} + 2w_d$.
- **`eval_discrete_preisach(p, weights, thresholds, init_states=None)`**:
  - Discrete Preisach relay bank evaluator with switch-up/switch-down thresholds $(\alpha_m, \beta_m)$.

---

## 3. Module 3 — `src/visco_codesign.py` (`Visco-CoDesign`)

- **`compute_critical_noise_threshold(G_eff_max, eps_req)`**: $\delta_{\text{crit}} = \frac{1}{2} G_{\text{eff}}^{(\max)} \epsilon_{\text{req}}$ (Theorem T3.2).
- **`compute_log_uniform_spectrum(tau_min, tau_max, K)`**: $\tau_k^* = \tau_{\min}(\tau_{\max}/\tau_{\min})^{(k-1)/(K-1)}$ (Theorem 1.1).
- **`compute_min_heterogeneous_channels(tau_min, tau_max, eps_req, delta, G_eff_max, r_max=2.0)`**: Feasibility check ($\delta \le \delta_{\text{crit}}$) and logarithmic channel ladder $N_{\min}$.
- **`optimize_modulus_budget_codesign(B_G, n_channels, K, dt, delta, ...)`**: Optimizes heterogeneous stiffness and signed reverse-creep allocation under $\sum_i (|G_{i,\infty}| + \sum_k |G_{i,k}|) \le B_G$ and returns `minimax_compression_ratio = homo_worst_diameter / hetero_worst_diameter`.

---

## 4. Master Theoretical Benchmark Verification Gate (`14/14 PASS`, `< 1e-12`)

**One-Click Reproduction** (runs in ~1.4 s on CPU, zero external data required):
```bash
python src/verify_master_benchmarks.py
```

`src/verify_master_benchmarks.py` is **physically isolated**: it implements its own independent raw forward equations (`indep_forward_pwl`, `indep_preisach`, `indep_check_legal_trajectory`) and never trusts internal solver status flags.

**Frozen Results** (`runs/phase2_algo_and_showdown/master_benchmark_table.csv`, `max_abs_error = 3.331e-16`):

| # | Benchmark ID | Subcase | Exact Rational | Computed Float | Abs Error | Indep Fwd Res | Status |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `STD-S0-A01-Bias` | `n=5_diameter` | `781/1024` | `0.762695312500000` | `0.00e+00` | `0.00e+00` | **PASS** |
| 2 | `STD-S0-A01-Decay` | `n=1_diameter` | `1/4` | `0.250000000000000` | `0.00e+00` | `0.00e+00` | **PASS** |
| 3 | `STD-S0-B01` | `n=1_diameter` | `1/10` | `0.100000000000000` | `8.33e-17` | `0.00e+00` | **PASS** |
| 4 | `STD-S1-A01-Homo` | `worst_collision_diameter` | `1/10` | `0.100000000000000` | `0.00e+00` | `0.00e+00` | **PASS** |
| 5 | `STD-S1-A01-Hetero` | `worst_collision_diameter` | `1/15` | `0.066666666666667` | `0.00e+00` | `0.00e+00` | **PASS** |
| 6 | `STD-S1-B01` | `post_wipeout_steady_output` | `3/4` | `0.750000000000000` | `0.00e+00` | `0.00e+00` | **PASS** |
| 7 | `STD-S2-A01` | `n=1_cal_perturbed_diameter` | `2/19` | `0.105263157894737` | `3.33e-16` | `7.22e-16` | **PASS** |
| 8a | `STD-T2-A01` | `equal_budget_2_2` | `1/5` | `0.200000000000000` | `0.00e+00` | `0.00e+00` | **PASS** |
| 8b | `STD-T2-A01` | `concentrated_budget_3_1` | `2/15` | `0.133333333333333` | `0.00e+00` | `0.00e+00` | **PASS** |
| 9a | `STD-T3-A01` | `homo_single_relax_hold` | `7/16` | `0.437500000000000` | `0.00e+00` | `0.00e+00` | **PASS** |
| 9b | `STD-T3-A01` | `hetero_dual_channel` | `1/5` | `0.200000000000000` | `0.00e+00` | `0.00e+00` | **PASS** |
| 10 | `STD-T4-A01` | `series_visco_hysteresis_reversal` | `3/20` | `0.150000000000000` | `8.33e-17` | `0.00e+00` | **PASS** |
| 11a | `STD-T5-A01` | `O(K^2)_vs_naive_2^K_lossless` | `67/8` | `8.375000000000000` | `0.00e+00` | `0.00e+00` | **PASS** |
| 11b | `STD-T5-A01` | `constrained_sat_terminal_dev` | `3/5` | `0.600000000000000` | `1.11e-16` | `0.00e+00` | **PASS** |
