# P62: Viscoelastic Hysteresis & History-Memory Identifiability Limits — R-DynInv & R-DynCert

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Certified dynamic set inversion (`R-DynInv`), system-level global collision certification (`R-DynCert`), and continuous-modulus passive relaxation-spectrum co-design (`Visco-CoDesign`) for viscoelastic and hysteretic soft force sensors.

---

## Overview

Soft elastomer, piezoresistive, optical-tactile, and inductive force sensors exhibit viscoelastic stress relaxation, creep, and rate-dependent hysteresis. Under bounded readout noise $\delta$, unknown baseline bias $b_0$, unknown initial internal memory $s(0)$, calibration uncertainty $\rho$, and hard saturation $\phi(u) = \min(u, S)$, point-wise inverse filters and black-box sequence models can fail silently on out-of-distribution (OOD) loading histories.

This repository provides three physically isolated, mathematically certified modules built on exact linear and mixed-integer linear programming (`scipy.optimize.linprog` / `scipy.optimize.milp` HiGHS):

- **`src/r_dyn_inv_solver.py` (`R-DynInv`)**: Observation-level banded LP dynamic set inverter using the unified exact piecewise-linear Boltzmann kernel ($\tilde{G}_k = \frac{G_k \tau_k}{\Delta t}(1 - e^{-\Delta t/\tau_k})$, $\alpha_k = e^{-\Delta t/\tau_k}$), strict online causal sliding-window inversion, augmented calibration-error tubes $\Delta_{\text{cal}}(\rho, n)$ (including initial-state amplification $\rho(Y_0 \alpha^n + B_0)$ and Theorem T5.2 discrete transient truncation margin $\eta_{\text{trans}}|\Delta y[n]|$), monotone Hammerstein PWL calibration, hard-saturation active-set relaxation, and explicit `ABSTAIN` certification.
- **`src/r_dyn_cert.py` (`R-DynCert`)**: System-level tri-state (`SEPARATED` / `COLLISION` with raw-forward verified witness pair / `UNRESOLVED`) global dynamic collision certifier with dual-track hard-saturation solving ($O(K^2)$ compression when output monotonicity is certified, automatic HiGHS MILP fallback capturing relaxation desaturation `0->1->0->0`), strict two-sided $[D_{\text{lower}}, D_{\text{upper}}]$ series viscoelastic-hysteresis certification with true nonlinear play verification, and dual `"shared"` / `"joint"` calibration uncertainty modes.
- **`src/visco_codesign.py` (`Visco-CoDesign`)**: Continuous physical modulus budget $B_G = \sum_i (|G_{i,\infty}| + \sum_k |G_{i,k}|)$ passive co-design ($G_{i,\infty}, G_{i,k} \ge 0$), physical differential reverse-creep readout with explicit $\sqrt{2}\delta$ / $2\delta$ noise propagation, controlled Group A–F ablation, and bilevel Minimax optimal relaxation-spectrum solver.

---

## V2.0 Benchmark & Empirical Summary

| Evaluation Track | Metric | Verified V2.0 Result | Artifact |
| :--- | :--- | :--- | :--- |
| **V1 + V2 Exact Theory Benchmarks** (`14` V1 + `4` V2 adversarial, incl. `STD-V2-T5-RELAX-7/30`) | Max absolute error vs exact rationals | **`18/18 PASS`** (`max_abs_error = 3.331e-16 < 1e-12`) | `runs/v2_cert_verification/V2_PHASE1_REPORT.txt` |
| **50-Instance Adversarial Property Fuzzing** ($K=4$: MILP saturation, play hysteresis, calibration) | False Safe / False Collision | **`0` False Safe, `0` False Collision** (MILP vs $2^K$ BF `1.332e-15`) | `runs/v2_cert_verification/v2_verification_results.json` |
| **3D Continuum Viscoelastic FEM** (Hex8, incl. nonzero preload OOD) | Frame-level enclosure violations | **`0` violations across `640/640` frames** (`MaxViol = 0.00e+00`) | `runs/stage1_prep/fem_enclosure_summary.csv` |
| **Soft Inductive Tactile (`test_ood_all`, M=8, strict online causal)** | Trajectory & valid-frame coverage / width | **`8/8` (`100.0%`, W95 `[67.6%, 100.0%]`), `0` violations (`MaxViol = 0.00e+00`), width `68.7% FS` (`10.01 N`)** vs Tikhonov Direct Inverse `213.28% FS` (3.1× tighter) | `runs/v2_final_showdown/soft_inductive_v2_final_audit.csv` |
| **REMODEL Opto-Tactile (`test_ood_all`, strict online causal)** | Conditional coverage on non-abstained frames | **`100.00%` (`9/9` valid OOD trajs, `MaxViol = 0.00e+00`)**, online PCA guard catches `100%` unseen `taxel-17` | `runs/v2_real_data_showdown/v2_showdown_summary.csv` |
| **Passive Co-Design Ablation (Group A–F, $B_G = 4.0$)** | Worst-case collision diameter vs optimal homogeneous Group B (`0.2714`) | **Group D (`0.1482`, `-45.4%`, `1.83×`) & Group E passive differential (`0.1569`, `-42.2%`, `1.73×`)** | `runs/v2_final_showdown/codesign_ablation_group_A_to_F.csv` |

---

## Quick Reproduction

Install dependencies (tested on Python 3.9–3.12):

```bash
pip install -r requirements.txt
```

### 1. Verify All V1 (14/14) + V2 (4/4) Benchmarks & 50-Case MILP Fuzzing (Zero External Data)
```bash
python src/verify_master_benchmarks.py
python src/verify_v2_certificates.py
```

### 2. Reproduce WP5 Group A–F Ablation & WP6 Bilevel Minimax Spectrum (Zero External Data)
```bash
python -c "from visco_codesign import run_codesign_ablation_A_to_F, run_bilevel_minimax_spectrum; print(run_codesign_ablation_A_to_F()); print(run_bilevel_minimax_spectrum())"
```

### 3. Reproduce 3D Continuum Viscoelastic FEM Audit (Zero External Data)
```bash
python src/fem_visco_3d.py
python src/verify_fem_enclosure.py
```

### 4. Optional: Reproduce Real-Data Three-Way Showdown (Public Zenodo Datasets)
Download archives into `data/raw/` using DOIs [`10.5281/zenodo.4680553`](https://doi.org/10.5281/zenodo.4680553) (REMODEL), [`10.5281/zenodo.5841687`](https://doi.org/10.5281/zenodo.5841687) (Empa), and [`10.5281/zenodo.4134899`](https://doi.org/10.5281/zenodo.4134899) (Soft Inductive), then run:
```bash
python src/prepare_datasets.py
python src/run_v2_real_data_showdown.py
python src/verify_v2_real_data.py
python src/run_v2_final_showdown.py
```
