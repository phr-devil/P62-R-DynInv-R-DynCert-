# P62: Viscoelastic Hysteresis & History-Memory Identifiability Limits — R-DynInv & R-DynCert

This repository contains the core certified dynamic inversion, system-level collision certification, and viscoelastic relaxation-spectrum co-design algorithms for **P62**, together with physically isolated verification suites and lightweight real-data audit artifacts.

## Core Algorithm Modules (`src/`)

- **`src/r_dyn_inv_solver.py`** — Observation-level banded LP dynamic set inverter (`R-DynInv`):
  - Exact piecewise-linear Boltzmann integration kernel ($\tilde{G}_k = \frac{G_k \tau_k}{\Delta t}(1 - e^{-\Delta t/\tau_k})$, $\alpha_k = e^{-\Delta t/\tau_k}$) with multi-channel signed (positive / reverse-creep negative) Prony positivity validation.
  - Unknown constant baseline bias $b_0 \in [-B_0, B_0]$, decaying Maxwell internal memory $s(0) \in [-Y_0, Y_0]$, and blind-start observations ($k_{\text{start}} \ge 0$).
  - Augmented calibration-error uncertainty tube $\Delta_{\text{cal}}(\rho, n)$ (Theorem 2.1 & T5.2), hard-saturation active-set mask, and explicit `ABSTAIN` certification.
- **`src/r_dyn_cert.py`** — System-level global dynamic collision certifier (`R-DynCert`):
  - Strict tri-state output (`SEPARATED`, `COLLISION` with raw-forward verified witness pair $(p_1, p_2)$, `UNRESOLVED`).
  - Theorem T5.1 $O(K^2)$ monotone hard-saturation branch compression (with naive $2^K \times 2^K$ equivalence verifier), Theorem T4.2 series viscoelastic-hysteresis deadzone $\mathcal{H}[\mathcal{V}[p]]$ collision certifier, and discrete Preisach Wipe-out evaluator.
- **`src/visco_codesign.py`** — Material relaxation-spectrum co-design & resource ladder solver (`Visco-CoDesign`):
  - Theorem T3.2 critical readout noise threshold $\delta_{\text{crit}}$ and logarithmic channel ladder $N_{\min}$, Theorem 1.1 log-uniform optimal spectrum $\tau_k^*$, and total modulus-budget heterogeneous co-design optimizer.

## Quick Verification: 11 Frozen Theory Benchmarks (`< 1e-12` Gate)

Requires Python 3.9+ with `numpy` and `scipy` (HiGHS LP solver):

```bash
python src/verify_master_benchmarks.py
```

All 11 frozen theoretical benchmarks (14 verification checks) are independently checked against raw forward physical equations and must pass with absolute error `< 1e-12` (`runs/phase2_algo_and_showdown/master_benchmark_verification.json`).

## Real-Data Three-Way Showdown & Audit Artifacts

- `src/run_real_data_showdown.py` & `src/verify_real_data_showdown.py`: Zero-leakage (`train`-only Prony ID, `val`-only $\delta_{\text{cal}}$ & subspace guard calibration) three-way comparison of Black-Box AI (`LSTM`, `1D-CNN`), Regularized Direct Prony Inverse, and `R-DynInv` across 3 real tactile/elastomer datasets (`remodel_opto_tactile`, `empa_piezoresistive_elastomer`, `soft_inductive_tactile`).
- Summary tables, independent verification JSONs, `SHA256SUMS`, and stage reports are archived under `runs/phase2_algo_and_showdown/`, `runs/stage1/`, and `runs/stage0_baseline/`.
- Raw and processed datasets (`data/raw/`, `data/processed/`) and neural network weights (`*.pt`) are intentionally excluded via `.gitignore`.
