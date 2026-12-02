"""
P62 Stage 1 Prep — Connectivity Smoke Test for R-DynInv & Independent Verifier.

IMPORTANT DISCLAIMER:
- This script is a CODE CONNECTIVITY & MATRIX DIMENSION SMOKE TEST ONLY.
- It is NOT the 62-T analytic benchmark (STD-S0-A01 / STD-S0-B01 remains PENDING_62T_VALUES).
- Checks:
  1. LP design matrix dimensions and explicit positive/negative Prony mode column concatenation.
  2. HiGHS LP recovery of mixed-sign Prony modal weights (positive creep + negative relaxation).
  3. Independent forward-residual closure via `verify_dyn_inv.py` (< 1e-12 discrepancy).
  4. Certified outer-enclosure soundness (zero violation) under bounded noise + unknown preload z0.
"""

import json
import os
import time
import numpy as np

from r_dyn_inv_solver import (
    build_signed_prony_design_matrix,
    fit_prony_channel_lp,
    solve_r_dyn_inv_enclosure_lp,
)
from verify_dyn_inv import (
    independent_prony_forward,
    summarize_verified_trajectories,
    verify_dyn_inv_trajectory,
)


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    dt = 0.05
    n_steps = 80
    taus = [0.25, 1.50]  # M = 2 Prony relaxation modes
    t = np.arange(n_steps) * dt

    # Smooth synthetic excitation strictly for code connectivity testing
    p_cal = 5.0 * np.sin(0.9 * t) ** 2 + 1.5 * np.sin(2.1 * t) ** 2

    # 1. Verify LP design matrix assembly dimensions & pos/neg Prony column concatenation
    Phi, layout = build_signed_prony_design_matrix(p_cal, dt=dt, taus=taus, include_bias=True)
    expected_cols = 1 + 2 * len(taus) + 1  # g0 + M pos + M neg + bias = 6
    assert Phi.shape == (n_steps, expected_cols), f"Unexpected Phi shape: {Phi.shape}"
    # Verify negative Prony columns are exact negation of positive Prony columns
    pos_cols = Phi[:, layout["col_layout"]["pos_prony_cols"]]
    neg_cols = Phi[:, layout["col_layout"]["neg_prony_cols"]]
    col_sign_err = float(np.max(np.abs(pos_cols + neg_cols)))
    assert col_sign_err == 0.0, f"Positive/Negative Prony column concatenation mismatch: {col_sign_err}"

    # 2. Ground-truth 2-channel mixed-sign Prony sensor (Ch0 positive lag, Ch1 negative overshoot/relaxation)
    true_channels = [
        {"g0": 1.20, "g_pos": [0.45, 0.25], "g_neg": [0.00, 0.00], "bias": 0.15},
        {"g0": 0.85, "g_pos": [0.00, 0.30], "g_neg": [0.40, 0.00], "bias": -0.10},
    ]
    # Generate calibration readout via the INDEPENDENT verifier recurrence
    Y_cal_clean = independent_prony_forward(p_cal, dt=dt, taus=taus, channels=true_channels, z0=[0.0, 0.0])

    # Identify signed Prony weights via HiGHS LP (zero regularization for exact recovery check)
    fitted_channels = []
    param_errors = []
    for c_idx in range(len(true_channels)):
        fit_res = fit_prony_channel_lp([p_cal], [Y_cal_clean[c_idx]], dt=dt, taus=taus, l1_reg=0.0, include_bias=True)
        fitted_channels.append(fit_res)
        true_signed = np.array(true_channels[c_idx]["g_pos"]) - np.array(true_channels[c_idx]["g_neg"])
        err_g0 = abs(fit_res["g0"] - true_channels[c_idx]["g0"])
        err_g = float(np.max(np.abs(fit_res["g_signed"] - true_signed)))
        err_b = abs(fit_res["bias"] - true_channels[c_idx]["bias"])
        param_errors.append({"channel": c_idx, "err_g0": err_g0, "err_g_signed": err_g, "err_bias": err_b, "r_inf_fit": fit_res["r_inf_fit"]})

    max_param_err = max(max(d["err_g0"], d["err_g_signed"], d["err_bias"]) for d in param_errors)
    assert max_param_err < 1e-10, f"LP Prony parameter recovery error too large: {max_param_err}"

    # 3. Test outer enclosure LP + independent verifier closure on 3 connectivity test trajectories
    #    (including non-zero unknown initial preload history z0_true != 0 and bounded measurement noise)
    noise_bound = 0.05
    test_cases = [
        ("smoke_traj_01_ramp", 4.0 * (1.0 - np.abs(2.0 * (t / t[-1]) - 1.0)), np.array([0.0, 0.0])),
        ("smoke_traj_02_hold", np.clip(4.0 * t, 0.0, 6.0) * (t < 2.8) + np.maximum(0.0, 6.0 - 5.0 * (t - 2.8)) * (t >= 2.8), np.array([0.0, 0.0])),
        ("smoke_traj_03_preload", 2.5 + 3.0 * np.sin(1.4 * t) ** 2, np.array([2.0, 1.8])),
    ]

    verified_records = []
    lp_counts = []
    for tid, p_true, z0_true in test_cases:
        Y_clean = independent_prony_forward(p_true, dt=dt, taus=taus, channels=true_channels, z0=z0_true)
        noise = rng.uniform(-noise_bound, noise_bound, size=Y_clean.shape)
        Y_meas = Y_clean + noise

        # Certified residual margin slightly above noise_bound (1.02x) with unknown z0 in [0, 3.0]
        sol = solve_r_dyn_inv_enclosure_lp(
            y_meas=Y_meas,
            dt=dt,
            taus=taus,
            channels=fitted_channels,
            delta_per_channel=[noise_bound * 1.02, noise_bound * 1.02],
            p_bounds=(0.0, 12.0),
            z0_bounds=(0.0, 3.0),
        )
        lp_counts.append(sol["n_lp_solved"])
        vrec = verify_dyn_inv_trajectory(
            trajectory_id=tid,
            y_meas=Y_meas,
            dt=dt,
            taus=taus,
            channels=fitted_channels,
            p_hat=sol["p_hat"],
            z0_hat=sol["z0_hat"],
            solver_r_star=sol["r_star"],
            p_lb=sol["p_lb"],
            p_ub=sol["p_ub"],
            p_true=p_true,
        )
        assert vrec["fwd_residual_closure_diff"] < 1e-12, (
            f"Forward residual closure mismatch: {vrec['fwd_residual_closure_diff']}"
        )
        assert vrec["max_enclosure_violation"] == 0.0, (
            f"Unexpected enclosure violation in smoke test: {vrec['max_enclosure_violation']}"
        )
        verified_records.append(vrec)

    summary = summarize_verified_trajectories(verified_records)
    elapsed = time.perf_counter() - t0

    report = {
        "purpose": "CONNECTIVITY_SMOKE_TEST_ONLY (NOT 62-T STD-S0-A01 / STD-S0-B01)",
        "elapsed_sec": round(elapsed, 4),
        "lp_design_matrix": {
            "shape": list(Phi.shape),
            "expected_cols_1_plus_2M_plus_bias": expected_cols,
            "pos_neg_prony_concat_err": col_sign_err,
            "col_layout": layout["col_layout"],
        },
        "prony_lp_recovery": {
            "max_param_error": max_param_err,
            "channels": param_errors,
        },
        "enclosure_smoke_summary": summary,
        "total_enclosure_lps_solved": int(sum(lp_counts)),
        "per_trajectory": verified_records,
        "smoke_test_passed": True,
    }

    out_dir = os.path.join("runs", "stage1_prep")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "smoke_test_dyn_inv_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"[SMOKE_TEST_PASS] Phi={tuple(Phi.shape)} (pos/neg concat err={col_sign_err:.1e}) | "
        f"max_param_err={max_param_err:.2e} | "
        f"worst_fwd_closure_diff={summary['worst_fwd_closure_diff']:.2e} | "
        f"worst_enclosure_violation={summary['worst_max_enclosure_violation']:.2e} | "
        f"traj_cov={summary['traj_covered_count']} ({summary['traj_coverage_pct']}%) | "
        f"time={elapsed:.3f}s"
    )


if __name__ == "__main__":
    main()
