# P62: Viscoelastic Hysteresis & History-Memory Identifiability Limits — R-DynInv & R-DynCert

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Certified dynamic set inversion (`R-DynInv`), system-level global collision certification (`R-DynCert`), and continuous-modulus passive relaxation-spectrum co-design (`Visco-CoDesign`) for viscoelastic and hysteretic soft force sensors.

---

## Core Modules (`src/`)

- **`src/r_dyn_inv_solver.py` (`R-DynInv`)**: Observation-level banded LP dynamic set inverter using the unified exact piecewise-linear Boltzmann kernel ($\tilde{G}_k = \frac{G_k \tau_k}{\Delta t}(1 - e^{-\Delta t/\tau_k})$, $\alpha_k = e^{-\Delta t/\tau_k}$), strict online causal sliding-window inversion, sign-safe multiplicative calibration-error preimage inversion (`use_multiplicative_rho`), exact 3-region hard-saturation active-set preimage (`y - r > S` infeasible, `y + r < S` two-sided, `y in [S-r, S+r]` union lower bound `u >= y - r`), Validation-Calibrated Empirical Transient Margin ($\eta_{\text{trans}}|\Delta y[n]|$), monotone Hammerstein PWL calibration, and explicit `ABSTAIN` certification.
- **`src/r_dyn_cert.py` (`R-DynCert`)**: System-level tri-state (`SEPARATED` / `COLLISION` with raw-forward verified witness pair / `UNRESOLVED`) global dynamic collision certifier featuring bilateral `p1_fixed` optimization (both `p1 - p2` and `p2 - p1`), dual-track hard-saturation solving ($O(K^2)$ branch compression when output monotonicity is certified, automatic HiGHS MILP fallback capturing relaxation desaturation `0->1->0->0`), strict two-sided $[D_{\text{lower}}, D_{\text{upper}}]$ series viscoelastic-hysteresis certification, and `"shared"` / `"joint"` calibration uncertainty modes with time-invariant constant-gain `(g1, g2)` witness LP verification.
- **`src/visco_codesign.py` (`Visco-CoDesign`)**: Continuous physical modulus budget $B_G = \sum_i (|G_{i,\infty}| + \sum_k |G_{i,k}|) = 4.0$ passive co-design ($G_{i,\infty}, G_{i,k} \ge 0$), fair homogeneous baseline (free common $\tau_0 \in [0.2, 20.0]\text{ s}$), mandatory Channel-1-only ablation, separated deterministic $L_\infty$ (`2*delta`) vs stochastic RMS (`sqrt(2)*delta`) differential noise propagation, and multi-start continuous Powell/Nelder-Mead numerical candidate spectrum search.

---

## V2.1 Verification & Empirical Summary

| Evaluation Track | Metric | Verified V2.1 Result | Artifact |
| :--- | :--- | :--- | :--- |
| **P0 Audit & 62-T Theory Regression Suite (`E01–E10, L01–L02, STD-V21-TRUE-HETERO`)** | 12 executable audit & theory benchmarks | **`12/12 PASS`** (`E01–E04`, `L01–L02`, `S0` 3-regime `E06`, `T1.1` `909/4480` `E07`, `E10` $\alpha$ endpoints, `STD-V21-TRUE-HETERO` **`-5.59%`** vs best free-$\tau_0$ homogeneous) | `runs/v21_audit_closure/p0_regression_results.json` |
| **V1 + V2 Exact Theory Benchmarks** (`14` V1 + `4` V2 adversarial) | Max absolute error vs exact rationals | **`18/18 PASS`** (`max_abs_error = 3.331e-16 < 1e-12`; `STD-V2-CAL-JOINT = 2/9 = 0.222222222222222`) | `runs/v2_cert_verification/V2_PHASE1_REPORT.txt` |
| **50-Instance Adversarial Property Fuzzing** ($K=4$: saturation MILP, play hysteresis, calibration) | False Safe / False Collision | **`0` False Safe, `0` False Collision** (MILP vs $2^K$ BF `1.332e-15`) | `runs/v2_cert_verification/v2_verification_results.json` |
| **3D Continuum Viscoelastic FEM** (Hex8, incl. nonzero preload OOD) | Frame-level outer-enclosure violations | **`0` violations across `640/640` frames** (`MaxViol = 0.00e+00`) | `runs/stage1_prep/fem_enclosure_summary.csv` |
| **Soft Inductive Tactile (`test_ood_all`, test-only, strict online causal)** | Valid-frame & trajectory coverage with Validation-Calibrated Empirical Transient Margin | **`8/8` (`100.0%`, W95 `[67.6%, 100.0%]`), `0` violations (`MaxViol = 0.00e+00`), width `68.7% FS` (`10.01 N`), `Use85% = 53.5%`** vs LSTM `39.8%` (`MaxViol 5.99 N`), 1D-CNN `52.0%` (`MaxViol 8.00 N`), Direct PWL `0.0%` (`213.28% FS`) | `runs/v2_final_showdown/soft_inductive_v2_final_audit.csv` |
| **REMODEL Opto-Tactile (`test_ood_all`, E16 exact-frame-aligned `2,230` frames)** | Conditional coverage on non-abstained frames | **`100.00%` (`9/9` valid OOD trajs, W95 `[70.1%, 100.0%]`, `MaxViol = 0.00e+00`)**, online PCA guard catches `100%` unseen `taxel-17` | `runs/v2_real_data_showdown/v2_showdown_summary.csv` |
| **Empa Piezoresistive Elastomer (`test-only`, E17 half-open zero-overlap slices)** | Precision-threshold audit | Honest **`100.0%` safe `ABSTAIN`** (`CondTraj = N/A`, `0` false certificates): current model & calibrated error tube cannot satisfy the 85% FS precision threshold | `runs/v2_real_data_showdown/V2_PHASE2_REPORT.txt` |
| **Fair Passive Co-Design Ablation (Group A–F, $B_G = 4.0$, free Group B $\tau_0$)** | Worst-case collision diameter & Ch1-only attribution | Fair homogeneous Group B (`0.14035`, $\tau_0=0.28\text{ s}$) matches Group D (`0.14035`, `Ch2Red = 0.0%`) under unconstrained budget concentration; under equal-channel budgets, heterogeneity yields `+0.65%` (Group C) and `+4.24%` (WP6 $N=4$ numerical candidate spectrum) | `runs/v2_final_showdown/codesign_ablation_group_A_to_F.csv` |

---

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── requirements.txt
├── src/
│   ├── r_dyn_inv_solver.py            # R-DynInv: exact PWL Boltzmann online causal LP inverter
│   ├── r_dyn_cert.py                  # R-DynCert: dual-track MILP & bilateral collision certifier
│   ├── visco_codesign.py              # Visco-CoDesign: fair passive ablation & continuous spectrum search
│   ├── test_audit_e01_e04_regression.py # 8-case P0 audit regression gate (E01–E04, L01–L02)
│   ├── verify_master_benchmarks.py    # Physically isolated 14-check V1 theory benchmark gate (< 1e-12)
│   ├── verify_v2_certificates.py      # Physically isolated V2 MILP, adversarial & 50-case fuzzing gate
│   ├── fem_visco_3d.py                # 3D Hex8 viscoelastic continuum FEM simulator
│   ├── verify_fem_enclosure.py        # Physically isolated 3D FEM enclosure verifier
│   ├── prepare_datasets.py            # Public Zenodo dataset cleaning & zero-overlap split pipeline
│   ├── models.py                      # Stage 0 LSTM & 1D-CNN architectures
│   ├── train_baseline.py              # Stage 0 black-box AI baseline trainer (train/val only)
│   ├── export_stage0_per_frame_preds.py # Export per-frame Stage 0 predictions for E16 frame alignment
│   ├── run_v2_real_data_showdown.py   # Strict online causal 3-dataset showdown runner
│   ├── verify_v2_real_data.py         # Physically isolated test-only E16-aligned verifier & RCW curves
│   └── run_v2_final_showdown.py       # WP5 fair Group A–F ablation, WP6 spectrum & WP3 closure runner
└── runs/
    ├── stage1_prep/                   # Frozen 3D FEM enclosure summary & verification JSON
    ├── v2_cert_verification/          # Frozen V1+V2 benchmark & 50-case fuzzing verification reports
    ├── v2_real_data_showdown/         # Frozen E16-aligned test-only showdown summary, RCW CSV & report
    ├── v2_final_showdown/             # Frozen WP5/WP6 ablation CSVs, WP3 closure CSV, report & SHA256SUMS
    └── v21_audit_closure/             # V2.1 P0 regression results & full audit closure report
```

---

## One-Click Reproduction

Install dependencies (verified on Python 3.9–3.12):

```bash
pip install -r requirements.txt
```

### Track A: Zero-External-Data Mathematical & Physical Gate Reproduction
Runs cleanly in any fresh environment with **no external datasets or checkpoints required**:
```bash
# 1. P0 Audit Regression Gate (8/8 PASS) + V1 (14/14) & V2 (4/4 + 50-Case MILP Fuzzing)
python src/test_audit_e01_e04_regression.py
python src/verify_master_benchmarks.py
python src/verify_v2_certificates.py

# 2. 3D Continuum Viscoelastic FEM Enclosure Audit (640/640 frames, 0 violations)
python src/fem_visco_3d.py
python src/verify_fem_enclosure.py
```

### Track B: Full Real-Data Reproduction (Including Stage 0 AI Baseline Training)
Download the 3 public CC-BY-4.0 Zenodo archives into `data/raw/` (`10.5281/zenodo.4680553`, `10.5281/zenodo.5841687`, `10.5281/zenodo.4134899`) and run the complete end-to-end chain:
```bash
# 1. Clean raw datasets with half-open non-overlapping splits & zero-overlap assertions
python src/prepare_datasets.py

# 2. Train Stage 0 AI baselines (LSTM & 1D-CNN, train/val only) and export per-frame test predictions
python src/train_baseline.py
python src/export_stage0_per_frame_preds.py

# 3. Run strict online causal showdown, E16-aligned independent verifier, and WP5/WP6/WP3 closure
python src/run_v2_real_data_showdown.py
python src/verify_v2_real_data.py
python src/run_v2_final_showdown.py
```
