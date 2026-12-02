# P62: Viscoelastic Hysteresis & History-Memory Identifiability Limits — R-DynInv & R-DynCert

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Certified dynamic set inversion (`R-DynInv`), system-level global collision certification (`R-DynCert`), and continuous-modulus passive relaxation-spectrum co-design (`Visco-CoDesign`) for viscoelastic and hysteretic soft force sensors.

---

## Core Modules (`src/`)

- **`src/r_dyn_inv_solver.py` (`R-DynInv`)**: Observation-level banded LP dynamic set inverter using the unified exact piecewise-linear Boltzmann kernel ($\tilde{G}_k = \frac{G_k \tau_k}{\Delta t}(1 - e^{-\Delta t/\tau_k})$, $\alpha_k = e^{-\Delta t/\tau_k}$), strict online causal sliding-window inversion, augmented calibration-error tubes $\Delta_{\text{cal}}(\rho, n)$ (including initial-state amplification $\rho(Y_0 \alpha^n + B_0)$ and Theorem T5.2 discrete transient truncation margin $\eta_{\text{trans}}|\Delta y[n]|$), monotone Hammerstein PWL calibration, hard-saturation active-set relaxation, and explicit `ABSTAIN` certification.
- **`src/r_dyn_cert.py` (`R-DynCert`)**: System-level tri-state (`SEPARATED` / `COLLISION` with raw-forward verified witness pair / `UNRESOLVED`) global dynamic collision certifier featuring dual-track hard-saturation solving ($O(K^2)$ branch compression when output monotonicity is certified, automatic HiGHS MILP fallback capturing relaxation desaturation `0->1->0->0`), strict two-sided $[D_{\text{lower}}, D_{\text{upper}}]$ series viscoelastic-hysteresis certification with true nonlinear play verification, and dual `"shared"` / `"joint"` calibration uncertainty modes.
- **`src/visco_codesign.py` (`Visco-CoDesign`)**: Continuous physical modulus budget $B_G = \sum_i (|G_{i,\infty}| + \sum_k |G_{i,k}|) = 4.0$ passive co-design ($G_{i,\infty}, G_{i,k} \ge 0$), physical differential reverse-creep readout with explicit $\sqrt{2}\delta$ / $2\delta$ noise propagation, controlled Group A–F ablation, and bilevel Minimax optimal relaxation-spectrum solver.

---

## V2.0 Verification & Empirical Summary

| Evaluation Track | Metric | Verified V2.0 Result | Artifact |
| :--- | :--- | :--- | :--- |
| **V1 + V2 Exact Theory Benchmarks** (`14` V1 + `4` V2 adversarial, incl. `STD-V2-T5-RELAX-7/30`) | Max absolute error vs exact rationals | **`18/18 PASS`** (`max_abs_error = 3.331e-16 < 1e-12`) | `runs/v2_cert_verification/V2_PHASE1_REPORT.txt` |
| **50-Instance Adversarial Property Fuzzing** ($K=4$: saturation MILP, play hysteresis, calibration) | False Safe / False Collision | **`0` False Safe, `0` False Collision** (MILP vs $2^K$ BF `1.332e-15`) | `runs/v2_cert_verification/v2_verification_results.json` |
| **3D Continuum Viscoelastic FEM** (Hex8, incl. nonzero preload OOD) | Frame-level outer-enclosure violations | **`0` violations across `640/640` frames** (`MaxViol = 0.00e+00`) | `runs/stage1_prep/fem_enclosure_summary.csv` |
| **Soft Inductive Tactile (`test_ood_all`, test-only, strict online causal)** | Trajectory & valid-frame coverage / width | **`8/8` (`100.0%`, W95 `[67.6%, 100.0%]`), `0` violations (`CondCov = 100.00%`, `MaxViol = 0.00e+00`), width `68.7% FS` (`10.01 N`)** vs Tikhonov Direct Inverse `213.28% FS` | `runs/v2_final_showdown/soft_inductive_v2_final_audit.csv` |
| **REMODEL Opto-Tactile (`test_ood_all`, test-only, strict online causal)** | Conditional coverage on non-abstained frames | **`100.00%` (`9/9` valid OOD trajs, `MaxViol = 0.00e+00`)**, online PCA guard catches `100%` unseen `taxel-17` | `runs/v2_real_data_showdown/v2_showdown_summary.csv` |
| **Empa Piezoresistive Elastomer (`test-only`)** | Strong rate-independent hysteresis diagnosis | Honest **`100.0%` safe `ABSTAIN`** (`0` false certificates) under both linear and monotone Hammerstein front-ends | `runs/v2_real_data_showdown/V2_PHASE2_REPORT.txt` |
| **Passive Co-Design Ablation (Group A–F, $B_G = 4.0$)** | Worst-case collision diameter vs optimal homogeneous Group B (`0.2714`) | **Group D (`0.1482`, `-45.4%`, `1.83×`) & Group E passive differential (`0.1569`, `-42.2%`, `1.73×`)** | `runs/v2_final_showdown/codesign_ablation_group_A_to_F.csv` |

---

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── requirements.txt
├── src/
│   ├── r_dyn_inv_solver.py          # R-DynInv: exact PWL Boltzmann online causal LP inverter
│   ├── r_dyn_cert.py                # R-DynCert: dual-track MILP & bilateral collision certifier
│   ├── visco_codesign.py            # Visco-CoDesign: continuous-budget passive ablation & bilevel spectrum
│   ├── verify_master_benchmarks.py  # Physically isolated 14-check V1 theory benchmark gate (< 1e-12)
│   ├── verify_v2_certificates.py    # Physically isolated V2 MILP, adversarial & 50-case fuzzing gate
│   ├── fem_visco_3d.py              # 3D Hex8 viscoelastic continuum FEM simulator
│   ├── verify_fem_enclosure.py      # Physically isolated 3D FEM enclosure verifier
│   ├── prepare_datasets.py          # Public Zenodo dataset cleaning & zero-leakage split pipeline
│   ├── run_v2_real_data_showdown.py # Strict online causal 3-dataset showdown runner
│   ├── verify_v2_real_data.py       # Physically isolated test-only verifier & Risk-Coverage-Width curves
│   └── run_v2_final_showdown.py     # WP5 Group A–F ablation, WP6 bilevel spectrum & WP3 closure runner
└── runs/
    ├── stage1_prep/                 # Frozen 3D FEM enclosure summary & verification JSON
    ├── v2_cert_verification/        # Frozen V1+V2 benchmark & 50-case fuzzing verification reports
    ├── v2_real_data_showdown/       # Frozen test-only showdown summary, Risk-Coverage-Width CSV & report
    └── v2_final_showdown/           # Frozen WP5/WP6 ablation CSVs, WP3 closure CSV, report & SHA256SUMS
```

---

## One-Click Reproduction

Install dependencies (verified on Python 3.9–3.12):

```bash
pip install -r requirements.txt
```

### 1. Reproduce V1 (14/14) & V2 (4/4 + 50-Case MILP Fuzzing) Certificate Gates (Zero External Data)
```bash
python src/verify_master_benchmarks.py
python src/verify_v2_certificates.py
```

### 2. Reproduce 3D Continuum Viscoelastic FEM Audit (Zero External Data)
```bash
python src/fem_visco_3d.py
python src/verify_fem_enclosure.py
```

### 3. Reproduce WP5 Co-Design Ablation, WP6 Bilevel Spectrum & Real-Data Showdown
Download the 3 public Zenodo archives into `data/raw/` (`10.5281/zenodo.4680553`, `10.5281/zenodo.5841687`, `10.5281/zenodo.4134899`) and run:
```bash
python src/prepare_datasets.py
python src/run_v2_real_data_showdown.py
python src/verify_v2_real_data.py
python src/run_v2_final_showdown.py
```
