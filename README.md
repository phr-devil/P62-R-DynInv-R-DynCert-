# P62: Viscoelastic Hysteresis & History-Memory Identifiability Limits — R-DynInv & R-DynCert

**Certified Dynamic Set Inversion, Global Collision Certification, and Relaxation-Spectrum Co-Design for Soft Viscoelastic & Hysteretic Force Sensors.**

---

## Collaborator Reading Order (`docs/`)

For co-authors and manuscript-writing assistants, please read the self-contained handoff package in the following order:

1. **[`docs/01_PAPER_BLUEPRINT.md`](docs/01_PAPER_BLUEPRINT.md)** — Core manuscript contributions, 4-stream literature differentiation (anti-collision positioning), and **Fig. 1 – Fig. 6** specifications mapped directly to exact `runs/` CSV/JSON columns.
2. **[`docs/02_THEORY_AND_PROOFS.md`](docs/02_THEORY_AND_PROOFS.md)** — Complete theoretical proofs (Rounds T1–T6) and exact rational benchmark derivations *(maintained by the theory group)*.
3. **[`docs/03_ALGORITHMS_AND_BENCHMARKS.md`](docs/03_ALGORITHMS_AND_BENCHMARKS.md)** — Mathematical input/output APIs of `r_dyn_inv_solver.py`, `r_dyn_cert.py`, and `visco_codesign.py`, three-layer `ABSTAIN` semantics, and the **14/14 PASS (`max_abs_error = 3.331e-16 < 1e-12`)** master benchmark table.
4. **[`docs/04_DATA_AND_BOUNDARIES.md`](docs/04_DATA_AND_BOUNDARIES.md)** — 3D Prony FEM (`640/640` frames zero violation), 3 public Zenodo datasets (DOIs & zero-leakage splits), three-way showdown metrics, and reviewer defense boundaries (including honest physical reasons for `ABSTAIN` on `empa` and `remodel` `taxel-17`).

---

## Empirical Highlights at a Glance

| Verification Track | Key Metric | Frozen Verified Result | Source File |
| :--- | :--- | :--- | :--- |
| **11 Frozen Theory Benchmarks** (14 checks) | Max absolute error vs exact rationals | **`3.331e-16`** (`14/14 PASS`, locked gate `< 1e-12`) | `runs/phase2_algo_and_showdown/master_benchmark_table.csv` |
| **3D Continuum Viscoelastic FEM** (Hex8) | Frame-level outer-enclosure violations | **`0` violations across `640/640` frames** (`MaxViol = 0.00e+00`) | `runs/stage1_prep/fem_enclosure_summary.csv` |
| **Real-Data 3-Way Showdown** (Zero Test Leakage) | `R-DynInv` non-abstained valid frames | **`4,009/4,009` covered (`0` violations, `MaxViol = 0.00e+00`)** | `runs/phase2_algo_and_showdown/real_data_showdown_summary.csv` |
| **Soft Inductive Tactile (`test_ood_all`, M=8)** | Certified width vs Tikhonov Direct Inverse | **`10.43 N` vs `31.07 N` (3.0× tighter)** at `8/8` (`100%`, Wilson 95% CI `[67.6%, 100.0%]`); LSTM & 1D-CNN `0/8` | `runs/phase2_algo_and_showdown/ANTIGRAVITY_STAGE_REPORT.txt` |

---

## One-Click Reproduction (Zero External Data Required)

Install dependencies (`Python 3.9–3.12`):

```bash
pip install -r requirements.txt
```

### 1. Reproduce All 11 Frozen Theoretical Benchmarks (`14/14 PASS`, `< 1e-12`, ~1.4 s)
```bash
python src/verify_master_benchmarks.py
```

### 2. Reproduce 3D Continuum Viscoelastic FEM Zero-Violation Audit (`640/640` frames)
```bash
python src/fem_visco_3d.py
python src/verify_fem_enclosure.py
```

### 3. Optional: Reproduce Real-Data Showdown (Public Zenodo Datasets)
Download the 3 public archives into `data/raw/` using DOIs [`10.5281/zenodo.4680553`](https://doi.org/10.5281/zenodo.4680553) (REMODEL), [`10.5281/zenodo.5841687`](https://doi.org/10.5281/zenodo.5841687) (Empa), and [`10.5281/zenodo.4134899`](https://doi.org/10.5281/zenodo.4134899) (Soft Inductive), then run:
```bash
python src/prepare_datasets.py
python src/run_real_data_showdown.py
python src/verify_real_data_showdown.py
```
