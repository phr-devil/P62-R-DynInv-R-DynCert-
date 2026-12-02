# P62: Viscoelastic Hysteresis & History-Memory Identifiability Limits — R-DynInv & R-DynCert

**Certified Dynamic Set Inversion, Global Collision Certification, and Relaxation-Spectrum Co-Design for Soft Viscoelastic & Hysteretic Force Sensors.**

---

## 1. Core Scientific Contributions

1. **Dynamic Trajectory Identifiability Limits & Preisach Wipe-out Scaling**:
   - Establishes exact finite-horizon identifiability bounds for viscoelastic and hysteretic soft sensors under bounded readout noise $\delta$, unknown constant baseline bias $b_0 \in [-B_0, B_0]$, decaying Maxwell internal memory $s(0) \in [-Y_0, Y_0]$, calibration uncertainty $\rho$, and one-sided hard saturation $\phi(u) = \min(u, S)$.
   - Quantifies the Preisach Wipe-out erasure mechanism and the resulting $O(\sqrt{\delta})$ degradation scaling when history memory is destroyed by local extrema.
2. **Timescale Heterogeneity & Reverse-Creep Differential Identifiability**:
   - Proves that homogeneous multi-channel arrays cannot break memory-induced ambiguity under a fixed modulus budget, whereas heterogeneous relaxation spectra ($\tau_k^* = \tau_{\min}(\tau_{\max}/\tau_{\min})^{(k-1)/(K-1)}$, Theorem 1.1) and signed reverse-creep differential modes strictly compress the Minimax worst-case collision diameter (Theorem T2 & T3.2).
3. **Three Physically Isolated Production Algorithm Modules (`src/`)**:
   - **`src/r_dyn_inv_solver.py` (`R-DynInv`)**: Observation-level banded HiGHS LP dynamic set inverter with exact piecewise-linear Boltzmann integration kernel ($\tilde{G}_k = \frac{G_k\tau_k}{\Delta t}(1 - e^{-\Delta t/\tau_k})$), signed Prony positivity validation, blind-start joint estimation of $(b_0, s(0))$, Theorem 2.1/T5.2 augmented uncertainty tube $\Delta_{\text{cal}}(\rho, n)$, hard-saturation active-set relaxation, and explicit `ABSTAIN` certification.
   - **`src/r_dyn_cert.py` (`R-DynCert`)**: System-level global dynamic collision certifier with strict tri-state output (`SEPARATED` / `COLLISION` with raw-forward verified witness pair / `UNRESOLVED`), Theorem T5.1 $O(K^2)$ monotone hard-saturation branch compression (losslessly replacing naive $2^K \times 2^K$ enumeration), Theorem T4.2 series viscoelastic-hysteresis deadzone $\mathcal{H}[\mathcal{V}[p]]$ certification, and discrete Preisach Wipe-out evaluation.
   - **`src/visco_codesign.py` (`Visco-CoDesign`)**: Analytic Theorem T3.2 critical noise threshold $\delta_{\text{crit}} = \frac{1}{2} G_{\text{eff}}^{(\max)} \epsilon_{\text{req}}$, logarithmic heterogeneous channel ladder $N_{\min}$, Theorem 1.1 log-uniform spectrum, and total modulus-budget co-design optimizer.

---

## 2. Empirical Highlights

| Verification Track | Key Metric | Result | Independent Audit Artifact |
| :--- | :--- | :--- | :--- |
| **11 Frozen Theory Benchmarks** (14 checks) | Max absolute error vs exact rationals | **`3.33e-16`** (`14/14 PASS`, gate `< 1e-12`) | `runs/phase2_algo_and_showdown/master_benchmark_table.csv` |
| **3D Continuum Viscoelastic FEM** (Hex8, incl. nonzero preload OOD) | Frame-level outer-enclosure violations | **`0` violations across `640/640` frames** (`MaxViol = 0.00e+00`) | `runs/stage1_prep/fem_enclosure_summary.csv` |
| **Real-Data 3-Way Showdown** (REMODEL, Empa, Soft Inductive; zero test leakage) | Non-abstained valid frames (`R-DynInv`) | **`4,009/4,009` covered (`0` violations, `MaxViol = 0.00e+00`)** | `runs/phase2_algo_and_showdown/real_data_showdown_summary.csv` |
| **Soft Inductive Tactile (`test_ood_all`, M=8)** | Certified interval width vs Tikhonov Direct Inverse | **`10.43 N` vs `31.07 N` (3.0× tighter)** at `8/8` (`100%`, Wilson 95% CI `[67.6%, 100.0%]`); LSTM & 1D-CNN `0/8` | `runs/phase2_algo_and_showdown/ANTIGRAVITY_STAGE_REPORT.txt` |

---

## 3. Repository Structure

```text
.
├── README.md
├── requirements.txt
├── src/
│   ├── r_dyn_inv_solver.py          # Core Module 1: R-DynInv banded LP set inverter
│   ├── r_dyn_cert.py                # Core Module 2: R-DynCert global collision certifier
│   ├── visco_codesign.py            # Core Module 3: Visco-CoDesign relaxation-spectrum solver
│   ├── verify_master_benchmarks.py  # Physically isolated 11-benchmark (< 1e-12) gate
│   ├── fem_visco_3d.py              # 3D Hex8 viscoelastic continuum FEM simulator
│   ├── verify_fem_enclosure.py      # Physically isolated 3D FEM enclosure verifier
│   ├── direct_prony_inverse.py      # White-box Direct Prony Inverse Filter baseline
│   ├── prepare_datasets.py          # Public Zenodo dataset cleaning & split generator
│   ├── run_real_data_showdown.py    # Zero-leakage 3-dataset showdown runner
│   ├── verify_real_data_showdown.py # Physically isolated containment & Wilson 95% CI verifier
│   └── build_phase2_report.py       # Stage report & SHA256SUMS generator/verifier
└── runs/
    ├── phase2_algo_and_showdown/    # 14/14 benchmark tables, showdown CSV/JSON, SHA256SUMS, report
    └── stage1_prep/                 # 3D FEM enclosure summary & verification JSON
```

---

## 4. Zero-External-Data One-Click Reproduction

Install dependencies (verified on Python 3.9–3.12 with `scipy` HiGHS):

```bash
pip install -r requirements.txt
```

### (1) Reproduce All 11 Frozen Theoretical Benchmarks (`14/14 PASS`, `< 1e-12`)
Requires **no external datasets** (~1.4 s on CPU):

```bash
python src/verify_master_benchmarks.py
```

Outputs `runs/phase2_algo_and_showdown/master_benchmark_verification.json` and `master_benchmark_table.csv`.

### (2) Reproduce 3D Continuum Viscoelastic FEM Zero-Violation Audit
Requires **no external datasets** (uses `scikit-fem` Hex8 mesh):

```bash
python src/fem_visco_3d.py
python src/verify_fem_enclosure.py
```

### (3) Optional: Reproduce Real-Data Three-Way Showdown (Public Zenodo Datasets)
Raw sensor datasets are excluded from Git tracking and publicly archived on Zenodo:
- **REMODEL Opto-Tactile Array (25-ch)**: DOI [`10.5281/zenodo.4680553`](https://doi.org/10.5281/zenodo.4680553)
- **Empa Piezoresistive Elastomer (60s Hold-Relaxation)**: DOI [`10.5281/zenodo.5841687`](https://doi.org/10.5281/zenodo.5841687)
- **Soft Inductive Tactile Sensor (20× Fast Step-Hold & Preload Shift)**: DOI [`10.5281/zenodo.4134899`](https://doi.org/10.5281/zenodo.4134899)

After placing the downloaded archives under `data/raw/`, run:

```bash
python src/prepare_datasets.py
python src/run_real_data_showdown.py
python src/verify_real_data_showdown.py
```
