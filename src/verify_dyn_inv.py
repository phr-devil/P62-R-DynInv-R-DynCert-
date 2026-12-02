"""
Independent Verifier for R-DynInv (P62 Stage 1 — Physically Isolated from r_dyn_inv_solver.py).

Strict P62 Audit Iron Laws:
1. ZERO imports from `r_dyn_inv_solver.py`.
2. Recomputes forward viscoelastic Prony response via an independent direct scalar/vector
   time-stepping recurrence (never reuses LP matrices).
3. Independently audits:
   - Forward residual closure: |indep_fwd_residual - solver_r_star|
   - Outer-enclosure soundness: max_enclosure_violation against true physical load p_true
   - Small-sample statistical discipline (Iron Law #4): reports BOTH independent
     trajectory-level coverage WITH EXACT CLOPPER-PEARSON 95% CONFIDENCE INTERVALS
     AND frame-level in-band fraction, plus ABSTAIN trigger rate.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import beta as beta_dist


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


def clopper_pearson_ci_95(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Exact Clopper-Pearson (1 - alpha) two-sided binomial confidence interval."""
    if n <= 0:
        return (0.0, 0.0)
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (lo, hi)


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
    abstained: bool = False,
    enclosure_tol: float = 1e-9,
) -> Dict[str, object]:
    """
    Independently verify one trajectory's R-DynInv solution (or baseline interval).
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
        "abstained": bool(abstained),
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

        if abstained:
            out.update({
                "n_eval_frames": 0,
                "max_enclosure_violation": float("nan"),
                "n_violation_frames": 0,
                "frame_in_enclosure_frac": float("nan"),
                "traj_covered": None,
                "mean_enclosure_width": float("nan"),
                "max_enclosure_width": float("nan"),
            })
        elif p_lb is not None and p_ub is not None:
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
    Small-sample compliant trajectory-level (with exact Clopper-Pearson 95% CI),
    frame-level, and ABSTAIN-aware aggregation.
    """
    m_total = len(records)
    assert m_total > 0
    abstain_recs = [r for r in records if r.get("abstained", False)]
    cert_recs = [r for r in records if not r.get("abstained", False)]
    n_abstain = len(abstain_recs)
    m_cert = len(cert_recs)

    # Selective (non-abstained) coverage AND overall non-abstained+covered counts
    k_cov = sum(int(r.get("traj_covered", 0)) for r in cert_recs)
    # Safe rate (either certified & covered, OR explicitly abstained without false guarantee)
    k_safe = k_cov + n_abstain

    cp_sel_lo, cp_sel_hi = clopper_pearson_ci_95(k_cov, m_cert) if m_cert > 0 else (0.0, 0.0)
    cp_all_lo, cp_all_hi = clopper_pearson_ci_95(k_cov, m_total)
    cp_safe_lo, cp_safe_hi = clopper_pearson_ci_95(k_safe, m_total)
    binom_se = math.sqrt((k_cov / m_cert) * (1.0 - k_cov / m_cert) / m_cert) if m_cert > 0 else 0.0

    total_eval_frames = sum(int(r.get("n_eval_frames", 0)) for r in cert_recs)
    total_viol_frames = sum(int(r.get("n_violation_frames", 0)) for r in cert_recs)
    pooled_frame_cov = (
        (total_eval_frames - total_viol_frames) / total_eval_frames if total_eval_frames > 0 else float("nan")
    )

    return {
        "n_independent_trajectories": m_total,
        "n_certified_trajectories": m_cert,
        "n_abstained_trajectories": n_abstain,
        "abstain_rate_pct": round(100.0 * n_abstain / m_total, 2),
        # Coverage among certified (non-abstained) trajectories
        "traj_covered_count": f"{k_cov}/{m_cert}" if m_cert > 0 else "0/0 (ALL_ABSTAIN)",
        "traj_coverage_pct": round(100.0 * k_cov / m_cert, 2) if m_cert > 0 else None,
        "traj_coverage_binom_se": round(binom_se, 4) if m_cert > 0 else None,
        "traj_coverage_clopper_pearson_95ci": (
            [round(100.0 * cp_sel_lo, 2), round(100.0 * cp_sel_hi, 2)] if m_cert > 0 else None
        ),
        # Unconditional coverage over all M trajectories (treating ABSTAIN as uncovered)
        "uncond_traj_covered_count": f"{k_cov}/{m_total}",
        "uncond_traj_coverage_pct": round(100.0 * k_cov / m_total, 2),
        "uncond_clopper_pearson_95ci": [round(100.0 * cp_all_lo, 2), round(100.0 * cp_all_hi, 2)],
        # Safety rate: covered OR properly ABSTAINED (zero false certificates)
        "safe_nonfalse_count": f"{k_safe}/{m_total}",
        "safe_nonfalse_pct": round(100.0 * k_safe / m_total, 2),
        "safe_clopper_pearson_95ci": [round(100.0 * cp_safe_lo, 2), round(100.0 * cp_safe_hi, 2)],
        "mean_per_traj_frame_in_enclosure_pct": (
            round(100.0 * float(np.mean([r["frame_in_enclosure_frac"] for r in cert_recs])), 4)
            if m_cert > 0
            else None
        ),
        "pooled_frame_in_enclosure_pct": (
            round(100.0 * pooled_frame_cov, 4) if m_cert > 0 else None
        ),
        "total_eval_frames": total_eval_frames,
        "total_violation_frames": total_viol_frames,
        "worst_max_enclosure_violation": (
            float(max(r["max_enclosure_violation"] for r in cert_recs)) if m_cert > 0 else 0.0
        ),
        "worst_fwd_closure_diff": float(max(r["fwd_residual_closure_diff"] for r in records)),
        "worst_point_max_abs_err": float(max(r["point_max_abs_err"] for r in records)),
        "mean_traj_point_rmse": float(np.mean([r["point_rmse"] for r in records])),
        "mean_traj_point_mae": float(np.mean([r["point_mae"] for r in records])),
        "mean_enclosure_width": (
            float(np.mean([r["mean_enclosure_width"] for r in cert_recs])) if m_cert > 0 else None
        ),
    }
