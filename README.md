# P62: Viscoelastic Hysteresis & History-Memory Identifiability Limits — R-DynInv & R-DynCert

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Certified dynamic set inversion (`R-DynInv`), system-level global collision certification (`R-DynCert`), and material relaxation-spectrum co-design (`Visco-CoDesign`) for viscoelastic and hysteretic soft force sensors.

---

## Overview

Soft elastomer, piezoresistive, optical-tactile, and inductive force sensors exhibit viscoelastic stress relaxation, creep, and rate-dependent hysteresis. Under bounded readout noise $\delta$, unknown baseline bias $b_0$, unknown initial internal memory $s(0)$, calibration uncertainty $\rho$, and hard saturation $\phi(u) = \min(u, S)$, point-wise inverse filters and black-box sequence models can fail silently on out-of-distribution (OOD) loading histories.

This repository provides three physically isolated, mathematically certified modules built on exact linear programming (`scipy.optimize.linprog` HiGHS):

- **`src/r_dyn_inv_solver.py` (`R-DynInv`)**: Observation-level banded LP dynamic set inverter using the exact piecewise-linear Boltzmann kernel ($\tilde{G}_k = \frac{G_k \tau_k}{\Delta t}(1 - e^{-\Delta t/\tau_k})$, $\alpha_k = e^{-\Delta t/\tau_k}$), multi-channel signed (positive / reverse-creep negative) Prony positivity validation, blind-start joint estimation of $(b_0, s(0))$, augmented calibration-error tubes $\Delta_{\text{cal}}(\rho, n)$, hard-saturation active-set relaxation, and explicit `ABSTAIN` certification.
- **`src/r_dyn_cert.py` (`R-DynCert`)**: System-level tri-state (`SEPARATED` / `COLLISION` with raw-forward verified witness pair / `UNRESOLVED`) global dynamic collision certifier, featuring $O(K^2)$ monotone hard-saturation branch compression (losslessly replacing naive $2^K \times 2^K$ enumeration), series viscoelastic-hysteresis deadzone $\mathcal{H}[\mathcal{V}[p]]$ certification, and discrete Preisach Wipe-out evaluation.
- **`src/visco_codesign.py` (`Visco-CoDesign`)**: Analytic critical readout noise threshold $\delta_{\text{crit}} = \frac{1}{2} G_{\text{eff}}^{(\max)} \epsilon_{\text{req}}$, logarithmic heterogeneous channel ladder $N_{\min}$, log-uniform optimal relaxation spectrum $\tau_k^* = \tau_{\min}(\tau_{\max}/\tau_{\min})^{(k-1)/(K-1)}$, and total modulus-budget co-design optimizer.

---

## Benchmark & Empirical Summary

| Evaluation Track | Metric | Verified Result | Artifact |
| :--- | :--- | :--- | :--- |
| **11 Exact Theoretical Benchmarks** (14 checks) | Max absolute error vs exact rationals | **`3.331e-16`** (`14/14 PASS`, gate `< 1e-12`) | `runs/phase2_algo_and_showdown/master_benchmark_table.csv` |
| **3D Continuum Viscoelastic FEM** (Hex8, incl. nonzero preload OOD) | Frame-level enclosure violations | **`0` violations across `640/640` frames** (`MaxViol = 0.00e+00`) | `runs/stage1_prep/fem_enclosure_summary.csv` |
| **Real-Data 3-Way Showdown** (REMODEL, Empa, Soft Inductive; zero test leakage) | `R-DynInv` non-abstained valid frames | **`4,009/4,009` covered (`0` violations, `MaxViol = 0.00e+00`)** | `runs/phase2_algo_and_showdown/real_data_showdown_summary.csv` |
| **Soft Inductive Tactile (`test_ood_all`, M=8)** | Certified width vs Tikhonov Direct Inverse | **`10.43 N` vs `31.07 N` (3.0× tighter)** at `8/8` (`100%`, Wilson 95% CI `[67.6%, 100.0%]`); LSTM & 1D-CNN `0/8` | `runs/phase2_algo_and_showdown/ANTIGRAVITY_STAGE_REPORT.txt` |

---

## Repository Structure

```text
.
├── LICENSE
├── README.md
├── requirements.txt
├── src/
│   ├── r_dyn_inv_solver.py          # R-DynInv: observation-level banded LP set inverter
│   ├── r_dyn_cert.py                # R-DynCert: system-level global collision certifier
│   ├── visco_codesign.py            # Visco-CoDesign: relaxation-spectrum & modulus-budget solver
│   ├── verify_master_benchmarks.py  # Physically isolated 11-benchmark (< 1e-12) verifier
│   ├── fem_visco_3d.py              # 3D Hex8 viscoelastic continuum FEM prototype
│   ├── verify_fem_enclosure.py      # Physically isolated 3D FEM enclosure verifier
│   ├── direct_prony_inverse.py      # White-box Direct Prony Inverse Filter baseline
│   ├── prepare_datasets.py          # Public Zenodo dataset cleaning & split pipeline
│   ├── run_real_data_showdown.py    # Zero-leakage 3-dataset showdown runner
│   ├── verify_real_data_showdown.py # Physically isolated containment & Wilson 95% CI verifier
│   └── build_phase2_report.py       # Report & SHA256SUMS generator/verifier
└── runs/
    ├── phase2_algo_and_showdown/    # Frozen benchmark tables, showdown CSV/JSON, SHA256SUMS, report
    └── stage1_prep/                 # Frozen 3D FEM enclosure summary & verification JSON
```

---

## Quick Reproduction

Install dependencies (tested on Python 3.9–3.12):

```bash
pip install -r requirements.txt
```

### 1. Verify All 11 Frozen Theoretical Benchmarks (Zero External Data, ~1.4 s)
```bash
python src/verify_master_benchmarks.py
```

### 2. Reproduce 3D Continuum Viscoelastic FEM Audit (Zero External Data)
```bash
python src/fem_visco_3d.py
python src/verify_fem_enclosure.py
```

### 3. Optional: Reproduce Real-Data Three-Way Showdown
Raw experimental archives are publicly available on Zenodo:
- **REMODEL Opto-Tactile Array**: [`10.5281/zenodo.4680553`](https://doi.org/10.5281/zenodo.4680553)
- **Empa Piezoresistive Elastomer**: [`10.5281/zenodo.5841687`](https://doi.org/10.5281/zenodo.5841687)
- **Soft Inductive Tactile Sensor**: [`10.5281/zenodo.4134899`](https://doi.org/10.5281/zenodo.4134899)

Place the downloaded archives in `data/raw/` and run:
```bash
python src/prepare_datasets.py
python src/run_real_data_showdown.py
python src/verify_real_data_showdown.py
```
