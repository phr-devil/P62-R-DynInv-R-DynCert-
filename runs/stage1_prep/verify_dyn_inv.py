"""
Independent Verifier for R-DynInv (P62 Stage 1 — Physically Isolated from r_dyn_inv_solver.py).

Strict P62 Audit Iron Laws:
1. ZERO imports from `r_dyn_inv_solver.py`.
2. Recomputes forward viscoelastic Prony response via an independent direct scalar/vector
   time-stepping recurrence (never reuses Toeplitz LP matrices).
3. Independently audits:
   - Forward residual closure: |indep_fwd_residual - solver_r_star|
   - Outer-enclosure soundness: max_enclosure_violation against true physical load p_true
   - Small-sample statistical discipline: reports BOTH independent trajectory-level coverage
     (with binomial SE and Wilson 95% CI) AND frame-level in-band fraction.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


def independent_prony_forward(
    p: np.ndarray,
    dt: float,
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
    z0: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Completely independent step-by-step causal Prony ODE recurrence:
        z_m[k] = exp(-dt/tau_m) * z_m[k-1] + (1 - exp(-dt/tau_m)) * p[k]
        y_c[k] = g0_c * p[k] + sum_m (g_pos_{c,m} - g_neg_{c,m}) * z_m[k] + bias_c
    """
    p_vec = np.asarray(p, dtype=np.float64).reshape(-1)
    n_steps = len(p_vec)
    m_modes = len(taus)
    n_ch = len(channels)

    alphas = np.array([math.exp(-dt / float(tau)) for tau in taus], dtype=np.float64)
    z_state = np.zeros(m_modes, dtype=np.float64) if z0 is None else np.asarray(z0, dtype=np.float64).copy()
    assert len(z_state) == m_modes

    # Step-by-step hereditary state evolution
    Z = np.zeros((n_steps, m_modes), dtype=np.float64)
    for k in range(n_steps):
        z_state = alphas * z_state + (1.0 - alphas) * p_vec[k]
        Z[k, :] = z_state

    Y_fwd = np.zeros((n_ch, n_steps), dtype=np.float64)
    for c, ch in enumerate(channels):
        g0 = float(ch["g0"])
        g_pos = np.asarray(ch["g_pos"], dtype=np.float64)
        g_neg = np.asarray(ch["g_neg"], dtype=np.float64)
        bias = float(ch.get("bias", 0.0))
        Y_fwd[c, :] = g0 * p_vec + Z @ (g_pos - g_neg) + bias

    return Y_fwd


def wilson_ci_95(k: int, n: int) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    phat = k / n
    denom = 1.0 + (z * z) / n
    center = (phat + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def verify_dyn_inv_trajectory(
    trajectory_id: str,
    y_meas: np.ndarray,
    dt: float,
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
    p_hat: np.ndarray,
    z0_hat: Optional[np.ndarray],
    solver_r_star: float,
    p_lb: Optional[np.ndarray] = None,
    p_ub: Optional[np.ndarray] = None,
    p_true: Optional[np.ndarray] = None,
    enclosure_tol: float = 1e-9,
) -> Dict[str, object]:
    """
    Independently verify one trajectory's R-DynInv solution.
    """
    Y_meas = np.asarray(y_meas, dtype=np.float64)
    if Y_meas.ndim == 1:
        Y_meas = Y_meas[None, :]

    Y_fwd = independent_prony_forward(p_hat, dt, taus, channels, z0=z0_hat)
    fwd_err = np.abs(Y_fwd - Y_meas)
    indep_max_fwd_res = float(np.max(fwd_err))
    per_ch_max_res = [float(np.max(fwd_err[c])) for c in range(Y_meas.shape[0])]
    fwd_closure_diff = abs(indep_max_fwd_res - float(solver_r_star))

    out: Dict[str, object] = {
        "trajectory_id": trajectory_id,
        "n_frames": int(Y_meas.shape[1]),
        "n_channels": int(Y_meas.shape[0]),
        "solver_r_star": float(solver_r_star),
        "independent_max_fwd_residual": indep_max_fwd_res,
        "per_channel_max_fwd_residual": per_ch_max_res,
        "fwd_residual_closure_diff": float(fwd_closure_diff),
    }

    if p_true is not None:
        pt = np.asarray(p_true, dtype=np.float64).reshape(-1)
        ph = np.asarray(p_hat, dtype=np.float64).reshape(-1)
        abs_err = np.abs(ph - pt)
        out["point_max_abs_err"] = float(np.max(abs_err))
        out["point_rmse"] = float(np.sqrt(np.mean(abs_err ** 2)))
        out["point_mae"] = float(np.mean(abs_err))

        if p_lb is not None and p_ub is not None:
            lb = np.asarray(p_lb, dtype=np.float64).reshape(-1)
            ub = np.asarray(p_ub, dtype=np.float64).reshape(-1)
            valid = np.isfinite(lb) & np.isfinite(ub)
            assert np.any(valid), f"No finite enclosure bounds for {trajectory_id}"
            assert np.all(ub[valid] >= lb[valid] - 1e-10), f"Inverted enclosure lb > ub in {trajectory_id}"
            viol_lo = np.maximum(0.0, lb[valid] - pt[valid])
            viol_hi = np.maximum(0.0, pt[valid] - ub[valid])
            viol = np.maximum(viol_lo, viol_hi)
            max_viol = float(np.max(viol))
            n_viol_frames = int(np.sum(viol > enclosure_tol))
            n_eval_frames = int(np.sum(valid))
            frame_in_frac = float(np.mean(viol <= enclosure_tol))
            traj_covered = int(max_viol <= enclosure_tol)

            widths = ub[valid] - lb[valid]
            out.update({
                "n_eval_frames": n_eval_frames,
                "max_enclosure_violation": max_viol,
                "n_violation_frames": n_viol_frames,
                "frame_in_enclosure_frac": frame_in_frac,
                "traj_covered": traj_covered,
                "mean_enclosure_width": float(np.mean(widths)),
                "max_enclosure_width": float(np.max(widths)),
            })

    return out


def summarize_verified_trajectories(records: List[Dict[str, object]]) -> Dict[str, object]:
    """
    Small-sample compliant trajectory-level AND frame-level aggregation.
    """
    m = len(records)
    assert m > 0
    k_cov = sum(int(r.get("traj_covered", 0)) for r in records)
    p_cov = k_cov / m
    binom_se = math.sqrt(p_cov * (1.0 - p_cov) / m)
    ci_lo, ci_hi = wilson_ci_95(k_cov, m)

    total_eval_frames = sum(int(r.get("n_eval_frames", 0)) for r in records)
    total_viol_frames = sum(int(r.get("n_violation_frames", 0)) for r in records)
    pooled_frame_cov = (
        (total_eval_frames - total_viol_frames) / total_eval_frames if total_eval_frames > 0 else 0.0
    )

    return {
        "n_independent_trajectories": m,
        "traj_covered_count": f"{k_cov}/{m}",
        "traj_coverage_pct": round(100.0 * p_cov, 2),
        "traj_coverage_binom_se": round(binom_se, 4),
        "traj_coverage_wilson95_ci": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "mean_per_traj_frame_in_enclosure_pct": round(
            100.0 * float(np.mean([r["frame_in_enclosure_frac"] for r in records])), 4
        ),
        "pooled_frame_in_enclosure_pct": round(100.0 * pooled_frame_cov, 4),
        "total_eval_frames": total_eval_frames,
        "total_violation_frames": total_viol_frames,
        "worst_max_enclosure_violation": float(max(r["max_enclosure_violation"] for r in records)),
        "worst_fwd_closure_diff": float(max(r["fwd_residual_closure_diff"] for r in records)),
        "worst_point_max_abs_err": float(max(r["point_max_abs_err"] for r in records)),
        "mean_traj_point_rmse": float(np.mean([r["point_rmse"] for r in records])),
        "mean_enclosure_width": float(np.mean([r["mean_enclosure_width"] for r in records])),
    }
