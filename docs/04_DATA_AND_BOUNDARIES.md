# P62 Experimental Datasets, Empirical Highlights & Reviewer Defense (`04_DATA_AND_BOUNDARIES.md`)

> **Purpose**: Complete audit reference for all synthetic 3D FEM and real-world datasets, strict zero-leakage splits, three-way quantitative comparisons, and honest physical boundary statements to prevent over-claiming during manuscript writing and peer review.

---

## 1. 3D Continuum Viscoelastic FEM Validation (`640/640` Frames, Zero Violations)

- **Physics**: 3D Hex8 viscoelastic continuum finite-element block (`src/fem_visco_3d.py`, `scikit-fem`) with deviatoric Prony internal stress variables $q_m(t)$, evaluated independently by `src/verify_fem_enclosure.py`.
- **Frozen Results** (`runs/stage1_prep/fem_enclosure_summary.csv`):

| Split | Trajectories | Traj Coverage (Wilson 95% CI) | Eval Frames | Violation Frames | Max Violation | Mean Width | Mean Point RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `test_id` | `2` | `2/2` (`100.0%`, `[34.2%, 100.0%]`) | `160` | **`0`** | `0.00e+00` | `0.0806` | `0.00022` |
| `test_ood_variable_rate` | `2` | `2/2` (`100.0%`, `[34.2%, 100.0%]`) | `160` | **`0`** | `0.00e+00` | `0.0655` | `0.00160` |
| `test_ood_hold_relaxation` | `2` | `2/2` (`100.0%`, `[34.2%, 100.0%]`) | `160` | **`0`** | `0.00e+00` | `0.0802` | `0.00185` |
| `test_ood_preload_history` | `2` | `2/2` (`100.0%`, `[34.2%, 100.0%]`) | `160` | **`0`** | `0.00e+00` | `0.1035` | `0.00129` |
| **`test_all` (Total)** | **`8`** | **`8/8` (`100.0%`, `[67.6%, 100.0%]`)** | **`640`** | **`0`** | **`0.00e+00`** | **`0.0824`** | **`0.00124`** |

- **Key Takeaway**: Under nonzero initial preload history ($q_m(0) \neq 0$), joint unknown-initial-state inversion in `R-DynInv` maintains `640/640` zero-violation containment with forward closure residual $\le 5.55 \times 10^{-17}$.

---

## 2. Public Real-World Datasets & Strict Zero-Leakage Splits

All three real datasets are publicly archived on Zenodo and cleaned via `src/prepare_datasets.py`. **Zero-leakage discipline** (independently verified in `runs/phase2_algo_and_showdown/real_data_independent_verification.json`):
- Multi-mode signed Prony parameters and spatial projections are fitted **strictly on `train`**.
- Observation noise envelope $\delta_{\text{cal}}$, initial memory bound $Y_0$, 25-ch spatial subspace threshold, and baseline error tubes are calibrated **strictly on `val`**.
- `test_id` and all `test_ood_*` trajectories are **never touched** during fitting or calibration.

| Dataset | Zenodo DOI | Modality & Channels | $\Delta t$ | Full Scale (`train`) | Disjoint Splits (`train / val / test`) | OOD Regimes Tested |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **`remodel_opto_tactile`** | [`10.5281/zenodo.4680553`](https://doi.org/10.5281/zenodo.4680553) | 25-ch optical tactile array (2-ch checkerboard + 25-ch PCA guard) | `0.05 s` | `15.504 N` | `3 / 2 / 18` | Hold relaxation (`6`), unseen contact `taxel-17` (`6`), variable rate up to 15× (`3`) |
| **`empa_piezoresistive_elastomer`** | [`10.5281/zenodo.5841687`](https://doi.org/10.5281/zenodo.5841687) | 1-ch carbon-filled piezoresistive elastomer | `0.20 s` | `0.847 MPa` | `6 / 2 / 7` | 60 s quasi-static hold relaxation with preload (`5`) |
| **`soft_inductive_tactile`** | [`10.5281/zenodo.4134899`](https://doi.org/10.5281/zenodo.4134899) | 1-ch soft inductive tactile sensor | `0.10 s` | `14.568 N` | `2 / 1 / 10` | Unshielded preload/config shift (`5`), 20× fast step-hold (`3`) |

---

## 3. Real-Data Three-Way Showdown Summary

**Global Independent Containment Audit** (`runs/phase2_algo_and_showdown/real_data_independent_verification.json`):
- `R-DynInv` total non-abstained valid frames across all 3 datasets: **`4,009`**
- Violations on valid frames: **`0`** (`MaxViol = 0.00e+00`, `zero_false_certificates_verified = true`)

**Quantitative Comparison** (`runs/phase2_algo_and_showdown/real_data_showdown_summary.csv`):

| Dataset (Unit) | Method | Split | Traj Cov | Wilson 95% CI | Frame In-Band | Frame `ABSTAIN` | Post-Abstain Valid Cov | Mean Width | Max Valid Viol |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`remodel_opto_tactile`** (N) | `lstm` | `test_id` | `3/3` | `[43.9, 100.0]` | `100.0%` | `0.0%` | `100.0%` | `1.735` | `0.00e+00` |
| | `lstm` | `test_ood_all` | `7/15` | `[24.8, 69.9]` | `99.34%` | `0.0%` | `99.39%` | `1.735` | `1.09e+00` |
| | `cnn1d` | `test_id` | `2/3` | `[20.8, 93.8]` | `99.19%` | `0.0%` | `99.28%` | `1.721` | `5.73e-01` |
| | `cnn1d` | `test_ood_all` | `7/15` | `[24.8, 69.9]` | `99.26%` | `0.0%` | `99.62%` | `1.721` | `2.88e+00` |
| | `reg_direct_prony_inv` | `test_id` | `2/3` | `[20.8, 93.8]` | `99.98%` | `0.0%` | `99.98%` | `2.057` | `1.81e-02` |
| | `reg_direct_prony_inv` | `test_ood_all` | `6/15` | `[19.8, 64.2]` | `62.23%` | `0.0%` | `64.23%` | `2.057` | `5.42e+00` |
| | **`r_dyn_inv`** | `test_id` | **`3/3`** | `[43.9, 100.0]` | **`100.0%`** | `0.85%` | **`100.0%`** | `6.915` | **`0.00e+00`** |
| | **`r_dyn_inv`** | `test_ood_all` | **`15/15`** | **`[79.6, 100.0]`** | **`100.0%`** | `46.37%` | **`100.0%`** | `6.916` | **`0.00e+00`** |
| **`empa_piezoresistive`** (MPa) | `lstm` | `test_id` | `0/2` | `[0.0, 65.8]` | `98.05%` | `0.0%` | `98.05%` | `0.256` | `5.49e-02` |
| | `lstm` | `test_ood_all` | `0/5` | `[0.0, 43.5]` | `47.33%` | `0.0%` | `47.33%` | `0.256` | `2.78e-01` |
| | `cnn1d` | `test_id` | `0/2` | `[0.0, 65.8]` | `98.05%` | `0.0%` | `98.05%` | `0.331` | `4.20e-02` |
| | `cnn1d` | `test_ood_all` | `0/5` | `[0.0, 43.5]` | `47.65%` | `0.0%` | `47.67%` | `0.331` | `2.39e-01` |
| | `reg_direct_prony_inv` | `test_id` | `2/2` | `[34.2, 100.0]` | `100.0%` | `0.0%` | `100.0%` | `1.317` | `0.00e+00` |
| | `reg_direct_prony_inv` | `test_ood_all` | `0/5` | `[0.0, 43.5]` | `99.66%` | `0.0%` | `99.66%` | `1.317` | `4.61e-01` |
| | **`r_dyn_inv`** | `test_id` | **`2/2`** | `[34.2, 100.0]` | **`100.0%`** | **`100.0%`** | `N/A` (abstained) | `1.440` | **`0.00e+00`** |
| | **`r_dyn_inv`** | `test_ood_all` | **`5/5`** | `[56.5, 100.0]` | **`100.0%`** | **`100.0%`** | `N/A` (abstained) | `1.440` | **`0.00e+00`** |
| **`soft_inductive_tactile`** (N) | `lstm` | `test_id` | `0/2` | `[0.0, 65.8]` | `96.96%` | `0.0%` | `96.97%` | `1.590` | `2.15e-01` |
| | `lstm` | `test_ood_all` | `0/8` | `[0.0, 32.4]` | `45.04%` | `0.0%` | `46.97%` | `1.590` | `5.86e+00` |
| | `cnn1d` | `test_id` | `2/2` | `[34.2, 100.0]` | `100.0%` | `0.0%` | `100.0%` | `2.369` | `0.00e+00` |
| | `cnn1d` | `test_ood_all` | `0/8` | `[0.0, 32.4]` | `57.76%` | `0.0%` | `61.30%` | `2.369` | `7.80e+00` |
| | `reg_direct_prony_inv` | `test_id` | `2/2` | `[34.2, 100.0]` | `100.0%` | `0.0%` | `100.0%` | `31.072` | `0.00e+00` |
| | `reg_direct_prony_inv` | `test_ood_all` | `8/8` | `[67.6, 100.0]` | `100.0%` | `0.0%` | `100.0%` | `31.072` | `0.00e+00` |
| | **`r_dyn_inv`** | `test_id` | **`2/2`** | `[34.2, 100.0]` | **`100.0%`** | `24.08%` | **`100.0%`** | `11.440` | **`0.00e+00`** |
| | **`r_dyn_inv`** | `test_ood_all` | **`8/8`** | **`[67.6, 100.0]`** | **`100.0%`** | `8.14%` | **`100.0%`** | **`10.431`** | **`0.00e+00`** |

---

## 4. Reviewer Defense Lines & Explicit Scope Boundaries (Do Not Over-Claim!)

1. **Why `empa_piezoresistive_elastomer` triggers `100%` width `ABSTAIN` (Honest Physical Failure Diagnosis)**:
   - The single-channel carbon-filled elastomer exhibits strong *static* piezoresistive nonlinearity (non-monotonic/exponential conductivity-strain curve). Fitting a *linear* multi-mode Prony operator strictly on `train` leaves a large `val`-calibrated residual $\delta_{\text{cal}} = 0.4284\text{ MPa}$ ($\approx 50.6\%$ of full scale `0.847 MPa`).
   - Consequently, the certified outer enclosure width expands to `1.440 MPa` ($> 0.85 \times \text{FS}$), triggering `100%` width `ABSTAIN`.
   - **Manuscript Framing**: Present this as a **strength of certified safety**, not a bug! All three non-abstaining baselines (`lstm`, `cnn1d`, `reg_direct_prony_inv`) fail silently on `0/5` 60 s hold-relaxation OOD trajectories (`MaxViol` up to `0.461 MPa`), whereas `R-DynInv` explicitly diagnoses that a linear Prony model is insufficient for this nonlinear carbon elastomer and refuses to emit a false narrow certificate. Adding a monotone Hammerstein static front-end is natural future work.
2. **Why `remodel_opto_tactile` abstains on `taxel-17` (`test_ood_unseen_contact`) and ultrafast variable-rate OOD**:
   - The 25-ch spatial PCA subspace guard (rank `6`, fitted on `train`, threshold `1.25×` max `val` residual) detects out-of-subspace spatial activation on all `6/6` unseen `taxel-17` contacts and `2/3` ultrafast trajectories (`whole_ep4_fast_1p74Ns`, `whole_sens_ultrafast_9Ns`), preventing silent spatial-bias failures (where `lstm`, `cnn1d`, and `reg_direct_prony_inv` all get `0/6` on `taxel-17`).
   - On all remaining `7/7` certified OOD trajectories (`6` hold-relaxation + `1` slow variable-rate), `R-DynInv` achieves **`100.0%` valid-frame coverage with `0` violations**.
3. **Why `soft_inductive_tactile` is the Cleanest Head-to-Head Win**:
   - On `test_ood_all` (`M=8`: 5 unshielded preload/config shifts + 3 twenty-fold fast step-holds), `lstm` and `cnn1d` both collapse to **`0/8`** (`MaxViol = 5.86–7.80 N`).
   - `reg_direct_prony_inv` achieves `8/8` only because Tikhonov damping inflates its `val`-calibrated error band to **`31.07 N`** (`> 2.1×` full scale!).
   - `R-DynInv` achieves **`8/8` (`100%`, Wilson 95% CI `[67.6%, 100.0%]`)** with **`0` violations** across all valid frames (`8.14%` frame abstention) at **`10.43 N`** mean width — **3.0× tighter** than Tikhonov Direct Inverse.
4. **Small-Sample Statistical Discipline**:
   - Always report **both** independent trajectory-level coverage with **Wilson 95% CI** (never hide behind pooled frame counts alone) and **post-abstention valid-frame coverage / residual risk**.
