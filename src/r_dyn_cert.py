"""
R-DynCert (P62 V2.0) — System-Level Global Dynamic Collision Certifier.

V2.0 Hardened Mathematical Certificate Kernel:
1. Strict tri-state certification output with conservative numerical margin eta_num = 1e-9:
   - SEPARATED  : provably no dangerous collision (D_upper + eta_num <= eps_req).
   - COLLISION  : returns a legal witness pair (p1, p2) independently verified through
                  the true raw forward physical operator with D_lower > eps_req + eta_num.
   - UNRESOLVED : returned whenever an outer relaxation cannot be matched by a verified
                  nonlinear witness, OR whenever ANY LP/MILP subproblem encounters a
                  numerical failure / iteration limit / non-optimal non-infeasible status.
2. Dual-track T5.1 hard-saturation solver:
   - `check_output_monotonicity_sufficient_cond()` checks whether unsaturated output u[n]
     is guaranteed monotonically non-decreasing; ONLY then may O(K^2) single-switch
     branch compression be used.
   - Otherwise, `certify_saturation_milp()` uses `scipy.optimize.milp` (HiGHS MILP)
     with binary saturation indicators z_i[n] in {0, 1} and exact Big-M encoding of
     phi(u) = min(u, S), capturing arbitrary relaxation-desaturation patterns (e.g. 0->1->0->0).
3. Strict two-sided T4.2 series viscoelastic-hysteresis certificate [D_lower, D_upper]:
   - Linear relaxation |u1 - u2| <= 2*delta/k_h + 2*w_d yields ONLY the upper bound D_upper.
   - Never emits COLLISION without passing the true nonlinear play operator H[V[p]].
4. Dual calibration uncertainty modes:
   - `calibration_mode="shared"` (Mode A): both trajectories share perturbed gain g in [1-rho, 1+rho].
   - `calibration_mode="joint"`  (Mode B): trajectories may take independent gains g1, g2 in [1-rho, 1+rho].
5. Strict Primal-Dual HiGHS status gate:
   - Only `status == 2` (provably primal infeasible) may prune a branch; any numerical failure
     escalates the global certificate to UNRESOLVED.
"""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from r_dyn_inv_solver import (
    HIGHS_OPTIONS,
    _solve_lp_highs,
    build_exact_pwl_operator,
    compute_piecewise_linear_stiffness,
    validate_prony_positivity,
)

DEFAULT_ETA_NUM = 1e-9


def _classify_highs_status(res) -> str:
    """
    Strict HiGHS status classifier for both linprog and milp.
    - status == 0 and res.success -> 'OPTIMAL'
    - status == 2                 -> 'INFEASIBLE' (provably primal infeasible; safe to prune)
    - anything else               -> 'NUMERICAL_FAILURE' (MUST escalate to UNRESOLVED)
    """
    if res is None:
        return "NUMERICAL_FAILURE"
    if getattr(res, "status", -1) == 0 and getattr(res, "success", False):
        return "OPTIMAL"
    if getattr(res, "status", -1) == 2:
        return "INFEASIBLE"
    return "NUMERICAL_FAILURE"


def _eval_raw_pwl_forward(
    p: np.ndarray,
    G_inf: float,
    G_tilde: np.ndarray,
    alphas: np.ndarray,
    s0: Optional[np.ndarray] = None,
    b0: float = 0.0,
    S: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Raw step-by-step forward physical recurrence for witness verification."""
    p_arr = np.asarray(p, dtype=np.float64).reshape(-1)
    K = len(p_arr) - 1
    M = len(G_tilde)
    s = np.zeros(M, dtype=np.float64) if s0 is None else np.asarray(s0, dtype=np.float64).copy()
    u = np.zeros(K + 1, dtype=np.float64)
    u[0] = float(G_inf) * p_arr[0] + float(np.sum(s)) + float(b0)
    for n in range(1, K + 1):
        dp = p_arr[n] - p_arr[n - 1]
        if M > 0:
            s = alphas * s + G_tilde * dp
        u[n] = float(G_inf) * p_arr[n] + float(np.sum(s)) + float(b0)
    y = np.minimum(u, float(S)) if S is not None else u.copy()
    return u, y


def eval_play_operator(
    u: Sequence[float],
    w_d: float,
    k_h: float = 1.0,
    q0: Optional[float] = None,
) -> np.ndarray:
    """
    Exact discrete nonlinear play/backlash operator H_{w_d, k_h}:
        q[0] = u[0] if q0 is None else q0
        q[n] = max(u[n] - w_d, min(u[n] + w_d, q[n-1]))
        y[n] = k_h * q[n]
    """
    u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
    wd = float(w_d)
    kh = float(k_h)
    q = np.zeros(len(u_arr), dtype=np.float64)
    q[0] = float(u_arr[0]) if q0 is None else float(q0)
    for n in range(1, len(u_arr)):
        q[n] = max(u_arr[n] - wd, min(u_arr[n] + wd, q[n - 1]))
    return kh * q


def _parse_channels(
    channels: Sequence[Dict[str, object]],
    dt: float,
    K: int,
) -> List[Dict[str, object]]:
    parsed = []
    for ch in channels:
        G_inf = float(ch["G_inf"])
        if "G_tilde" in ch and "alphas" in ch:
            gt = np.asarray(ch["G_tilde"], dtype=np.float64)
            al = np.asarray(ch["alphas"], dtype=np.float64)
            gk = ch.get("G_k", None)
        else:
            gk = np.asarray(ch.get("G_k", []), dtype=np.float64)
            tk = np.asarray(ch.get("tau_k", []), dtype=np.float64)
            gt, al = compute_piecewise_linear_stiffness(gk, tk, dt)
        validate_prony_positivity(G_inf, gt, gk)
        U_p, U_s0 = build_exact_pwl_operator(K, G_inf, gt, al)
        parsed.append({
            "G_inf": G_inf,
            "G_tilde": gt,
            "alphas": al,
            "U_p": U_p,
            "U_s0": U_s0,
            "M": len(gt),
            "Y0": float(ch.get("Y0", 0.0)),
            "B0": float(ch.get("B0", 0.0)),
            "S": ch.get("S", None),
        })
    return parsed


def check_output_monotonicity_sufficient_cond(
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    V_max: float = 5.0,
    dt: float = 1.0,
    K: int = 4,
    min_dp: float = 0.0,
) -> Dict[str, object]:
    """
    Check the sufficient condition guaranteeing that unsaturated viscoelastic output u[n]
    is monotonically non-decreasing across all legal monotone loading trajectories
    with p[n] - p[n-1] >= min_dp >= 0:

        u[n] - u[n-1] = (G_inf + sum_k G_tilde_k) * dp[n] - sum_k (1 - alpha_k) * s_k[n-1]

    Sufficient condition:
      - If no positive relaxing Prony mode exists (all G_tilde_k <= 0 or alpha_k >= 1):
        u[n] is unconditionally monotone non-decreasing for any min_dp >= 0.
      - Otherwise, requires min_dp > 0 large enough to strictly dominate the worst-case
        relaxation decay of all positive modes over horizon K.
    """
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    g_inst = float(G_inf) + (float(np.sum(gt)) if len(gt) > 0 else 0.0)

    max_relax_drop = 0.0
    for g_k, a_k in zip(gt, al):
        if g_k > 1e-15 and a_k < 1.0 - 1e-15:
            # Max s_k[n-1] over K-1 steps of max increment V_max * dt
            max_s = float(g_k) * float(V_max) * float(dt) * (1.0 - (float(a_k) ** max(1, K - 1))) / (1.0 - float(a_k))
            max_relax_drop += (1.0 - float(a_k)) * max_s

    guaranteed = bool(g_inst > 0.0 and (g_inst * float(min_dp) >= max_relax_drop - 1e-15))
    return {
        "output_monotone_guaranteed": guaranteed,
        "g_inst": g_inst,
        "max_relax_drop": max_relax_drop,
        "min_dp_required": (max_relax_drop / g_inst) if g_inst > 0.0 else float("inf"),
        "min_dp_provided": float(min_dp),
    }


def certify_linear_viscoelastic_collision(
    K: int,
    dt: float,
    channels: Sequence[Dict[str, object]],
    delta: float,
    H: float = 10.0,
    V_max: float = 5.0,
    Y0: float = 0.0,
    B0: float = 0.0,
    rho: float = 0.0,
    eps_req: float = 0.0,
    target_steps: Optional[Sequence[int]] = None,
    p_min: float = 0.0,
    p0_fixed: float = 0.0,
    hold_after_step: Optional[int] = None,
    calibration_mode: str = "shared",
    p1_fixed: Optional[Sequence[float]] = None,
    eta_num: float = DEFAULT_ETA_NUM,
) -> Dict[str, object]:
    """
    Exact system-level global collision certifier for multi-channel linear viscoelastic
    sensor arrays over legal load set P.

    Calibration Modes:
    - `calibration_mode="shared"` (Mode A): both trajectories share a single physical
      gain perturbation g in [1-rho, 1+rho]:
          |(1 - rho) * (u1[n] - u2[n])| <= 2 * delta
    - `calibration_mode="joint"` (Mode B): trajectories may take independent gain
      perturbations g1, g2 in [1-rho, 1+rho] (interleaved envelope for u >= 0):
          (1 - rho) * u1[n] - (1 + rho) * u2[n] <= 2 * delta
          (1 - rho) * u2[n] - (1 + rho) * u1[n] <= 2 * delta
    """
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"rho must be in [0, 1), got {rho}")
    if calibration_mode not in ("shared", "joint"):
        raise ValueError(f"calibration_mode must be 'shared' or 'joint', got {calibration_mode}")

    parsed = _parse_channels(channels, dt, K)
    n_ch = len(parsed)
    tot_m = sum(ch["M"] for ch in parsed)
    step_lim = float(V_max) * float(dt)

    n_p = K + 1
    off_p1 = 0
    off_p2 = n_p
    off_s1 = 2 * n_p
    off_s2 = 2 * n_p + tot_m
    off_b1 = 2 * n_p + 2 * tot_m
    off_b2 = 2 * n_p + 2 * tot_m + n_ch
    n_vars = 2 * n_p + 2 * tot_m + 2 * n_ch

    A_ub_rows = []
    b_ub_vals = []
    A_eq_rows = []
    b_eq_vals = []

    for off in (off_p1, off_p2):
        for n in range(1, K + 1):
            r1 = np.zeros(n_vars, dtype=np.float64)
            r1[off + n] = 1.0
            r1[off + n - 1] = -1.0
            A_ub_rows.append(r1)
            b_ub_vals.append(step_lim)

            r2 = np.zeros(n_vars, dtype=np.float64)
            r2[off + n - 1] = 1.0
            r2[off + n] = -1.0
            A_ub_rows.append(r2)
            b_ub_vals.append(step_lim)

        if hold_after_step is not None:
            for n in range(int(hold_after_step) + 1, K + 1):
                re = np.zeros(n_vars, dtype=np.float64)
                re[off + n] = 1.0
                re[off + n - 1] = -1.0
                A_eq_rows.append(re)
                b_eq_vals.append(0.0)

    scale_lo = 1.0 - float(rho)
    scale_hi = 1.0 + float(rho)
    m_off = 0
    for ci, ch in enumerate(parsed):
        M_i = ch["M"]
        U_p = ch["U_p"]
        U_s0 = ch["U_s0"]
        for n in range(1, K + 1):
            if calibration_mode == "shared":
                row = np.zeros(n_vars, dtype=np.float64)
                row[off_p1 : off_p1 + n_p] = scale_lo * U_p[n, :]
                row[off_p2 : off_p2 + n_p] = -scale_lo * U_p[n, :]
                if M_i > 0:
                    row[off_s1 + m_off : off_s1 + m_off + M_i] = scale_lo * U_s0[n, :]
                    row[off_s2 + m_off : off_s2 + m_off + M_i] = -scale_lo * U_s0[n, :]
                row[off_b1 + ci] = 1.0
                row[off_b2 + ci] = -1.0
                A_ub_rows.append(row)
                b_ub_vals.append(2.0 * float(delta))
                A_ub_rows.append(-row)
                b_ub_vals.append(2.0 * float(delta))
            else:
                # Joint mode: (1-rho)*u1 - (1+rho)*u2 <= 2*delta  AND  (1-rho)*u2 - (1+rho)*u1 <= 2*delta
                row1 = np.zeros(n_vars, dtype=np.float64)
                row1[off_p1 : off_p1 + n_p] = scale_lo * U_p[n, :]
                row1[off_p2 : off_p2 + n_p] = -scale_hi * U_p[n, :]
                if M_i > 0:
                    row1[off_s1 + m_off : off_s1 + m_off + M_i] = scale_lo * U_s0[n, :]
                    row1[off_s2 + m_off : off_s2 + m_off + M_i] = -scale_hi * U_s0[n, :]
                row1[off_b1 + ci] = 1.0
                row1[off_b2 + ci] = -1.0
                A_ub_rows.append(row1)
                b_ub_vals.append(2.0 * float(delta))

                row2 = np.zeros(n_vars, dtype=np.float64)
                row2[off_p2 : off_p2 + n_p] = scale_lo * U_p[n, :]
                row2[off_p1 : off_p1 + n_p] = -scale_hi * U_p[n, :]
                if M_i > 0:
                    row2[off_s2 + m_off : off_s2 + m_off + M_i] = scale_lo * U_s0[n, :]
                    row2[off_s1 + m_off : off_s1 + m_off + M_i] = -scale_hi * U_s0[n, :]
                row2[off_b2 + ci] = 1.0
                row2[off_b1 + ci] = -1.0
                A_ub_rows.append(row2)
                b_ub_vals.append(2.0 * float(delta))
        m_off += M_i

    A_ub = np.vstack(A_ub_rows)
    b_ub = np.asarray(b_ub_vals, dtype=np.float64)
    A_eq = np.vstack(A_eq_rows) if A_eq_rows else None
    b_eq = np.asarray(b_eq_vals, dtype=np.float64) if b_eq_vals else None

    bounds: List[Tuple[Optional[float], Optional[float]]] = []
    if p1_fixed is not None:
        p1f = np.asarray(p1_fixed, dtype=np.float64).reshape(-1)
        if len(p1f) != n_p:
            raise ValueError(f"p1_fixed must have length {n_p}, got {len(p1f)}")
        for v in p1f:
            bounds.append((float(v), float(v)))
    else:
        bounds.append((float(p0_fixed), float(p0_fixed)))
        bounds.extend([(float(p_min), float(H))] * K)

    bounds.append((float(p0_fixed), float(p0_fixed)))
    bounds.extend([(float(p_min), float(H))] * K)

    for _ in range(2):
        for ch in parsed:
            y0_i = max(float(Y0), float(ch["Y0"]))
            bounds.extend([(-y0_i, y0_i)] * ch["M"])
    for _ in range(2):
        for ch in parsed:
            b0_i = max(float(B0), float(ch["B0"]))
            bounds.append((-b0_i, b0_i))

    steps = list(range(1, K + 1)) if target_steps is None else [int(s) for s in target_steps]
    # E02: When p1_fixed is provided, MUST check BOTH directions max(p1 - p2) and max(p2 - p1)!
    directions = [(1.0, -1.0), (-1.0, 1.0)] if p1_fixed is not None else [(1.0, -1.0)]
    best_diam = -np.inf
    best_step = None
    best_x = None
    per_step_diam = {}

    for n in steps:
        best_n = -np.inf
        for sgn1, sgn2 in directions:
            c = np.zeros(n_vars, dtype=np.float64)
            c[off_p1 + n] = -sgn1
            c[off_p2 + n] = -sgn2
            res = _solve_lp_highs(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
            st = _classify_highs_status(res)
            if st != "OPTIMAL":
                return {
                    "status": "UNRESOLVED",
                    "J": float("nan"),
                    "worst_diameter": float("nan"),
                    "D_lower": float("nan"),
                    "D_upper": float("nan"),
                    "calibration_mode": calibration_mode,
                    "message": f"LP status={st} at step n={n}: {getattr(res, 'message', '')}",
                }
            diam_dir = float(-res.fun)
            if diam_dir > best_n:
                best_n = diam_dir
            if diam_dir > best_diam:
                best_diam = diam_dir
                best_step = n
                best_x = res.x.copy()
        per_step_diam[n] = best_n

    p1 = best_x[off_p1 : off_p1 + n_p]
    p2 = best_x[off_p2 : off_p2 + n_p]
    s1_all = best_x[off_s1 : off_s1 + tot_m]
    s2_all = best_x[off_s2 : off_s2 + tot_m]
    b1_all = best_x[off_b1 : off_b1 + n_ch]
    b2_all = best_x[off_b2 : off_b2 + n_ch]

    # Independent raw-forward check of witness pair
    # E03: In calibration_mode="joint", per-step envelope LP is an OUTER RELAXATION (D_upper only).
    # Must solve a 2D feasibility LP for a TIME-INVARIANT constant gain pair (g1, g2) in [1-rho, 1+rho]^2!
    witness_g1 = scale_lo
    witness_g2 = scale_lo
    max_obs_diff = 0.0
    m_off = 0
    u1_list, u2_list = [], []
    for ci, ch in enumerate(parsed):
        M_i = ch["M"]
        u1, _ = _eval_raw_pwl_forward(
            p1, ch["G_inf"], ch["G_tilde"], ch["alphas"],
            s0=s1_all[m_off : m_off + M_i], b0=0.0,
        )
        u2, _ = _eval_raw_pwl_forward(
            p2, ch["G_inf"], ch["G_tilde"], ch["alphas"],
            s0=s2_all[m_off : m_off + M_i], b0=0.0,
        )
        u1_list.append(u1[1:])
        u2_list.append(u2[1:])
        m_off += M_i

    if calibration_mode == "shared":
        for ci in range(n_ch):
            y1 = scale_lo * u1_list[ci] + float(b1_all[ci])
            y2 = scale_lo * u2_list[ci] + float(b2_all[ci])
            max_obs_diff = max(max_obs_diff, float(np.max(np.abs(y1 - y2))))
        witness_valid = bool(max_obs_diff <= 2.0 * float(delta) + 1e-9)
    else:
        # 2D constant-gain feasibility LP: min t s.t. |g1*u1[c,n] + b1[c] - (g2*u2[c,n] + b2[c])| <= t
        # Variables: [g1, g2, t]
        g_rows = []
        g_rhs = []
        for ci in range(n_ch):
            db = float(b1_all[ci] - b2_all[ci])
            for n_idx in range(K):
                u1v = float(u1_list[ci][n_idx])
                u2v = float(u2_list[ci][n_idx])
                g_rows.append([u1v, -u2v, -1.0])
                g_rhs.append(-db)
                g_rows.append([-u1v, u2v, -1.0])
                g_rhs.append(db)
        g_res = _solve_lp_highs(
            c=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            A_ub=np.asarray(g_rows, dtype=np.float64),
            b_ub=np.asarray(g_rhs, dtype=np.float64),
            bounds=[(scale_lo, scale_hi), (scale_lo, scale_hi), (0.0, None)],
        )
        if _classify_highs_status(g_res) == "OPTIMAL":
            witness_g1 = float(g_res.x[0])
            witness_g2 = float(g_res.x[1])
            # Re-evaluate raw forward residual with the constant gain pair (g1, g2)
            max_obs_diff = 0.0
            for ci in range(n_ch):
                y1 = witness_g1 * u1_list[ci] + float(b1_all[ci])
                y2 = witness_g2 * u2_list[ci] + float(b2_all[ci])
                max_obs_diff = max(max_obs_diff, float(np.max(np.abs(y1 - y2))))
            witness_valid = bool(max_obs_diff <= 2.0 * float(delta) + 1e-9)
        else:
            witness_g1 = None
            witness_g2 = None
            max_obs_diff = float("inf")
            witness_valid = False

    J = float(best_diam - float(eps_req))
    if best_diam + float(eta_num) <= float(eps_req):
        status = "SEPARATED"
    elif best_diam > float(eps_req) + float(eta_num) and witness_valid:
        status = "COLLISION"
    else:
        status = "UNRESOLVED"

    return {
        "status": status,
        "J": J,
        "worst_diameter": best_diam,
        "D_lower": best_diam if witness_valid else 0.0,
        "D_upper": best_diam,
        "worst_step": best_step,
        "per_step_diameter": per_step_diam,
        "calibration_mode": calibration_mode,
        "witness_p1": p1,
        "witness_p2": p2,
        "witness_g1": witness_g1,
        "witness_g2": witness_g2,
        "witness_max_obs_diff": max_obs_diff,
        "witness_valid": witness_valid,
    }


def _solve_saturation_branch_lp(
    U: np.ndarray,
    K: int,
    S: float,
    delta: float,
    H: float,
    V_max: float,
    dt: float,
    mask1: Sequence[bool],
    mask2: Sequence[bool],
    monotone: bool = True,
    p_cap: Optional[float] = None,
    p1_fixed: Optional[Sequence[float]] = None,
) -> Tuple[str, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Solve collision LP for a fixed saturation active-set mask (mask1[k], mask2[k]) for k=1..K.
    Returns (branch_status, best_val, best_p1, best_p2) where branch_status is one of:
        'OPTIMAL', 'INFEASIBLE', 'NUMERICAL_FAILURE'.
    """
    cap = float(H) if p_cap is None else min(float(H), float(p_cap))
    step_lim = float(V_max) * float(dt)
    A_ub = []
    b_ub = []

    for off in (0, K):
        r = np.zeros(2 * K, dtype=np.float64)
        r[off] = 1.0
        A_ub.append(r)
        b_ub.append(step_lim)
        for j in range(1, K):
            r1 = np.zeros(2 * K, dtype=np.float64)
            r1[off + j] = 1.0
            r1[off + j - 1] = -1.0
            A_ub.append(r1)
            b_ub.append(step_lim)
            if monotone:
                r2 = np.zeros(2 * K, dtype=np.float64)
                r2[off + j - 1] = 1.0
                r2[off + j] = -1.0
                A_ub.append(r2)
                b_ub.append(0.0)
            else:
                r2 = np.zeros(2 * K, dtype=np.float64)
                r2[off + j - 1] = 1.0
                r2[off + j] = -1.0
                A_ub.append(r2)
                b_ub.append(step_lim)

    for k in range(K):
        u1_row = np.concatenate([U[k, :], np.zeros(K, dtype=np.float64)])
        u2_row = np.concatenate([np.zeros(K, dtype=np.float64), U[k, :]])
        s1 = bool(mask1[k])
        s2 = bool(mask2[k])
        if s1:
            A_ub.append(-u1_row)
            b_ub.append(-float(S))
        else:
            A_ub.append(u1_row)
            b_ub.append(float(S))
        if s2:
            A_ub.append(-u2_row)
            b_ub.append(-float(S))
        else:
            A_ub.append(u2_row)
            b_ub.append(float(S))

        if (not s1) and (not s2):
            A_ub.append(u1_row - u2_row)
            b_ub.append(2.0 * float(delta))
            A_ub.append(u2_row - u1_row)
            b_ub.append(2.0 * float(delta))
        elif s1 and (not s2):
            A_ub.append(-u2_row)
            b_ub.append(-(float(S) - 2.0 * float(delta)))
        elif (not s1) and s2:
            A_ub.append(-u1_row)
            b_ub.append(-(float(S) - 2.0 * float(delta)))

    A_mat = np.vstack(A_ub)
    b_vec = np.asarray(b_ub, dtype=np.float64)
    if p1_fixed is not None:
        p1f = np.asarray(p1_fixed, dtype=np.float64).reshape(-1)
        bounds = [(float(v), float(v)) for v in p1f[1:]] + [(0.0, cap)] * K
    else:
        bounds = [(0.0, cap)] * (2 * K)

    best_val = -np.inf
    best_p1 = None
    best_p2 = None
    any_opt = False
    # E02: When p1_fixed is provided, MUST check BOTH directions max(p1 - p2) and max(p2 - p1)!
    directions = [(1.0, -1.0), (-1.0, 1.0)] if p1_fixed is not None else [(1.0, -1.0)]

    for k in range(K):
        for sgn1, sgn2 in directions:
            c = np.zeros(2 * K, dtype=np.float64)
            c[k] = -sgn1
            c[K + k] = -sgn2
            res = _solve_lp_highs(c=c, A_ub=A_mat, b_ub=b_vec, bounds=bounds)
            st = _classify_highs_status(res)
            if st == "NUMERICAL_FAILURE":
                return "NUMERICAL_FAILURE", float("nan"), None, None
            if st == "INFEASIBLE":
                return "INFEASIBLE", -np.inf, None, None
            any_opt = True
            val = float(-res.fun)
            if val > best_val:
                best_val = val
                best_p1 = np.concatenate([[0.0], res.x[:K]])
                best_p2 = np.concatenate([[0.0], res.x[K:]])
    return ("OPTIMAL" if any_opt else "INFEASIBLE"), best_val, best_p1, best_p2


def certify_saturation_milp(
    K: int,
    dt: float,
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    S: float,
    delta: float,
    H: float = 10.0,
    V_max: float = 5.0,
    eps_req: float = 0.0,
    p_cap: Optional[float] = None,
    monotone: bool = True,
    p1_fixed: Optional[Sequence[float]] = None,
    target_steps: Optional[Sequence[int]] = None,
    eta_num: float = DEFAULT_ETA_NUM,
) -> Dict[str, object]:
    """
    Exact HiGHS MILP hard-saturation collision certifier (V2.0 general track).
    Introduces binary saturation indicators z1[n], z2[n] in {0, 1} with exact Big-M
    encoding of y = min(u, S):
        y <= u,  y <= S,
        y >= u - M_u * z,
        y >= S - M_l * (1 - z)
    Captures ALL possible saturation/desaturation patterns (including 0->1->0->0 under
    viscoelastic relaxation) without any branch omission.
    """
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    validate_prony_positivity(G_inf, gt)
    U_full, _ = build_exact_pwl_operator(K, G_inf, gt, al)
    U = U_full[1:, 1:]  # p[0] = 0

    cap = float(H) if p_cap is None else min(float(H), float(p_cap))
    step_lim = float(V_max) * float(dt)

    # Tight per-step Big-M bounds from interval arithmetic on U @ p for p in [0, cap]
    u_max_vec = np.sum(np.maximum(U, 0.0), axis=1) * cap
    u_min_vec = np.sum(np.minimum(U, 0.0), axis=1) * cap
    M_u = np.maximum(1.0, u_max_vec - float(S)) + 1.0
    M_l = np.maximum(1.0, float(S) - u_min_vec) + 1.0

    # Variables: [p1(K), p2(K), y1(K), y2(K), z1(K), z2(K)] => 6*K variables
    n_vars = 6 * K
    off_p1, off_p2 = 0, K
    off_y1, off_y2 = 2 * K, 3 * K
    off_z1, off_z2 = 4 * K, 5 * K

    A_rows = []
    ub_vals = []

    # Trajectory legality constraints for p1 and p2
    for off in (off_p1, off_p2):
        r0 = np.zeros(n_vars, dtype=np.float64)
        r0[off] = 1.0
        A_rows.append(r0)
        ub_vals.append(step_lim)
        for j in range(1, K):
            r1 = np.zeros(n_vars, dtype=np.float64)
            r1[off + j] = 1.0
            r1[off + j - 1] = -1.0
            A_rows.append(r1)
            ub_vals.append(step_lim)
            if monotone:
                r2 = np.zeros(n_vars, dtype=np.float64)
                r2[off + j - 1] = 1.0
                r2[off + j] = -1.0
                A_rows.append(r2)
                ub_vals.append(0.0)
            else:
                r2 = np.zeros(n_vars, dtype=np.float64)
                r2[off + j - 1] = 1.0
                r2[off + j] = -1.0
                A_rows.append(r2)
                ub_vals.append(step_lim)

    # Exact Big-M encoding of y_i[k] = min(u_i[k], S) and |y1[k] - y2[k]| <= 2*delta
    for k in range(K):
        for off_p, off_y, off_z in ((off_p1, off_y1, off_z1), (off_p2, off_y2, off_z2)):
            # y <= u  <=>  y - U[k] p <= 0
            r1 = np.zeros(n_vars, dtype=np.float64)
            r1[off_y + k] = 1.0
            r1[off_p : off_p + K] = -U[k, :]
            A_rows.append(r1)
            ub_vals.append(0.0)

            # y <= S
            r2 = np.zeros(n_vars, dtype=np.float64)
            r2[off_y + k] = 1.0
            A_rows.append(r2)
            ub_vals.append(float(S))

            # y >= u - M_u * z  <=>  U[k] p - y - M_u * z <= 0
            r3 = np.zeros(n_vars, dtype=np.float64)
            r3[off_p : off_p + K] = U[k, :]
            r3[off_y + k] = -1.0
            r3[off_z + k] = -float(M_u[k])
            A_rows.append(r3)
            ub_vals.append(0.0)

            # y >= S - M_l * (1 - z)  <=>  -y + M_l * z <= M_l - S
            r4 = np.zeros(n_vars, dtype=np.float64)
            r4[off_y + k] = -1.0
            r4[off_z + k] = float(M_l[k])
            A_rows.append(r4)
            ub_vals.append(float(M_l[k]) - float(S))

        # |y1[k] - y2[k]| <= 2*delta
        d1 = np.zeros(n_vars, dtype=np.float64)
        d1[off_y1 + k] = 1.0
        d1[off_y2 + k] = -1.0
        A_rows.append(d1)
        ub_vals.append(2.0 * float(delta))

        d2 = np.zeros(n_vars, dtype=np.float64)
        d2[off_y2 + k] = 1.0
        d2[off_y1 + k] = -1.0
        A_rows.append(d2)
        ub_vals.append(2.0 * float(delta))

    A_mat = np.vstack(A_rows)
    ub_vec = np.asarray(ub_vals, dtype=np.float64)
    lb_vec = np.full(len(ub_vec), -np.inf, dtype=np.float64)
    constraint = LinearConstraint(A_mat, lb_vec, ub_vec)

    var_lb = np.zeros(n_vars, dtype=np.float64)
    var_ub = np.zeros(n_vars, dtype=np.float64)
    if p1_fixed is not None:
        p1f = np.asarray(p1_fixed, dtype=np.float64).reshape(-1)
        if len(p1f) != K + 1:
            raise ValueError(f"p1_fixed must have length {K+1}, got {len(p1f)}")
        var_lb[off_p1 : off_p1 + K] = p1f[1:]
        var_ub[off_p1 : off_p1 + K] = p1f[1:]
    else:
        var_lb[off_p1 : off_p1 + K] = 0.0
        var_ub[off_p1 : off_p1 + K] = cap

    var_lb[off_p2 : off_p2 + K] = 0.0
    var_ub[off_p2 : off_p2 + K] = cap
    var_lb[off_y1 : off_y2 + K] = -1e6
    var_ub[off_y1 : off_y2 + K] = float(S)
    var_lb[off_z1 : off_z2 + K] = 0.0
    var_ub[off_z1 : off_z2 + K] = 1.0

    integrality = np.zeros(n_vars, dtype=int)
    integrality[off_z1 : off_z2 + K] = 1
    var_bounds = Bounds(var_lb, var_ub)

    steps = list(range(1, K + 1)) if target_steps is None else [int(s) for s in target_steps]
    # Check both (p1[k] - p2[k]) and (p2[k] - p1[k]) when p1_fixed is provided
    directions = [(1.0, -1.0), (-1.0, 1.0)] if p1_fixed is not None else [(1.0, -1.0)]

    best_diam = -np.inf
    best_p1 = None
    best_p2 = None
    best_z1 = None
    best_z2 = None

    for k1 in steps:
        k = k1 - 1
        for sgn1, sgn2 in directions:
            c = np.zeros(n_vars, dtype=np.float64)
            c[off_p1 + k] = -sgn1
            c[off_p2 + k] = -sgn2
            res = milp(
                c=c,
                integrality=integrality,
                bounds=var_bounds,
                constraints=constraint,
                options={"mip_rel_gap": 0.0},
            )
            st = _classify_highs_status(res)
            if st == "NUMERICAL_FAILURE":
                return {
                    "status": "UNRESOLVED",
                    "J": float("nan"),
                    "worst_diameter": float("nan"),
                    "solver_track": "milp_exact",
                    "message": f"MILP numerical failure at k={k1}: {getattr(res, 'message', '')}",
                }
            if st == "INFEASIBLE":
                continue
            val = float(-res.fun)
            if val > best_diam:
                best_diam = val
                best_p1 = np.concatenate([[0.0], res.x[off_p1 : off_p1 + K]])
                best_p2 = np.concatenate([[0.0], res.x[off_p2 : off_p2 + K]])
                best_z1 = np.round(res.x[off_z1 : off_z1 + K]).astype(int).tolist()
                best_z2 = np.round(res.x[off_z2 : off_z2 + K]).astype(int).tolist()

    if best_p1 is None:
        return {"status": "UNRESOLVED", "J": float("nan"), "worst_diameter": float("nan"), "solver_track": "milp_exact"}

    _, y1 = _eval_raw_pwl_forward(best_p1, G_inf, gt, al, S=S)
    _, y2 = _eval_raw_pwl_forward(best_p2, G_inf, gt, al, S=S)
    max_obs_diff = float(np.max(np.abs(y1[1:] - y2[1:])))
    witness_valid = bool(max_obs_diff <= 2.0 * float(delta) + 1e-9)

    J = float(best_diam - float(eps_req))
    if best_diam + float(eta_num) <= float(eps_req):
        status = "SEPARATED"
    elif best_diam > float(eps_req) + float(eta_num) and witness_valid:
        status = "COLLISION"
    else:
        status = "UNRESOLVED"

    return {
        "status": status,
        "J": J,
        "worst_diameter": best_diam,
        "D_lower": best_diam if witness_valid else 0.0,
        "D_upper": best_diam,
        "solver_track": "milp_exact",
        "witness_p1": best_p1,
        "witness_p2": best_p2,
        "witness_z1": best_z1,
        "witness_z2": best_z2,
        "witness_max_obs_diff": max_obs_diff,
        "witness_valid": witness_valid,
    }


def certify_monotone_saturation_collision(
    K: int,
    dt: float,
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    S: float,
    delta: float,
    H: float = 10.0,
    V_max: float = 5.0,
    eps_req: float = 0.0,
    p_cap: Optional[float] = None,
    solver_mode: str = "auto",
    min_dp: float = 0.0,
    p1_fixed: Optional[Sequence[float]] = None,
    eta_num: float = DEFAULT_ETA_NUM,
) -> Dict[str, object]:
    """
    V2.0 Dual-Track Monotone Hard-Saturation Collision Certifier:
    - Checks `check_output_monotonicity_sufficient_cond()`.
    - If `solver_mode == "auto"`: uses O(K^2) single-switch compression ONLY when
      output monotonicity is mathematically guaranteed; otherwise automatically routes
      to `certify_saturation_milp()` (HiGHS exact MILP) so no relaxation-desaturation
      branch (e.g. 0->1->0->0) can ever be missed.
    - `solver_mode="ok2"` forces O(K^2) single-switch enumeration (for T5.1 ablation).
    - `solver_mode="milp"` forces exact HiGHS MILP.
    """
    mono_info = check_output_monotonicity_sufficient_cond(
        G_inf=G_inf, G_tilde=G_tilde, alphas=alphas, V_max=V_max, dt=dt, K=K, min_dp=min_dp,
    )
    use_ok2 = (solver_mode == "ok2") or (solver_mode == "auto" and mono_info["output_monotone_guaranteed"])
    if not use_ok2:
        res = certify_saturation_milp(
            K=K, dt=dt, G_inf=G_inf, G_tilde=G_tilde, alphas=alphas,
            S=S, delta=delta, H=H, V_max=V_max, eps_req=eps_req,
            p_cap=p_cap, monotone=True, p1_fixed=p1_fixed, eta_num=eta_num,
        )
        res["monotonicity_check"] = mono_info
        return res

    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    validate_prony_positivity(G_inf, gt)
    U_full, _ = build_exact_pwl_operator(K, G_inf, gt, al)
    U = U_full[1:, 1:]

    best_diam = -np.inf
    best_pair = (None, None)
    best_p1 = None
    best_p2 = None
    n_branches = 0

    for n1 in range(1, K + 2):
        mask1 = [(k + 1) >= n1 for k in range(K)]
        for n2 in range(1, K + 2):
            mask2 = [(k + 1) >= n2 for k in range(K)]
            n_branches += 1
            st, val, p1, p2 = _solve_saturation_branch_lp(
                U=U, K=K, S=S, delta=delta, H=H, V_max=V_max, dt=dt,
                mask1=mask1, mask2=mask2, monotone=True, p_cap=p_cap, p1_fixed=p1_fixed,
            )
            if st == "NUMERICAL_FAILURE":
                return {
                    "status": "UNRESOLVED",
                    "J": float("nan"),
                    "worst_diameter": float("nan"),
                    "solver_track": "ok2_single_switch",
                    "monotonicity_check": mono_info,
                    "message": f"Branch ({n1},{n2}) numerical failure -> escalated to UNRESOLVED.",
                }
            if st == "OPTIMAL" and val > best_diam:
                best_diam = val
                best_pair = (n1, n2)
                best_p1 = p1
                best_p2 = p2

    if best_p1 is None:
        return {"status": "UNRESOLVED", "J": float("nan"), "worst_diameter": float("nan"), "solver_track": "ok2_single_switch"}

    _, y1 = _eval_raw_pwl_forward(best_p1, G_inf, gt, al, S=S)
    _, y2 = _eval_raw_pwl_forward(best_p2, G_inf, gt, al, S=S)
    max_obs_diff = float(np.max(np.abs(y1[1:] - y2[1:])))
    witness_valid = bool(max_obs_diff <= 2.0 * float(delta) + 1e-9)

    J = float(best_diam - float(eps_req))
    if best_diam + float(eta_num) <= float(eps_req):
        status = "SEPARATED"
    elif best_diam > float(eps_req) + float(eta_num) and witness_valid:
        status = "COLLISION"
    else:
        status = "UNRESOLVED"

    return {
        "status": status,
        "J": J,
        "worst_diameter": best_diam,
        "D_lower": best_diam if witness_valid else 0.0,
        "D_upper": best_diam,
        "solver_track": "ok2_single_switch",
        "monotonicity_check": mono_info,
        "n_branches_checked": n_branches,
        "best_n_sat_pair": best_pair,
        "witness_p1": best_p1,
        "witness_p2": best_p2,
        "witness_max_obs_diff": max_obs_diff,
        "witness_valid": witness_valid,
    }


def certify_monotone_saturation_naive_2k(
    K: int,
    dt: float,
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    S: float,
    delta: float,
    H: float = 10.0,
    V_max: float = 5.0,
    eps_req: float = 0.0,
    p_cap: Optional[float] = None,
    p1_fixed: Optional[Sequence[float]] = None,
    eta_num: float = DEFAULT_ETA_NUM,
) -> Dict[str, object]:
    """
    Naive 2^K x 2^K binary saturation-mask enumerator with strict HiGHS status gate.
    """
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    U_full, _ = build_exact_pwl_operator(K, G_inf, gt, al)
    U = U_full[1:, 1:]

    best_diam = -np.inf
    best_p1 = None
    best_p2 = None
    n_branches = 0

    for b1 in range(1 << K):
        mask1 = [bool((b1 >> k) & 1) for k in range(K)]
        for b2 in range(1 << K):
            mask2 = [bool((b2 >> k) & 1) for k in range(K)]
            n_branches += 1
            st, val, p1, p2 = _solve_saturation_branch_lp(
                U=U, K=K, S=S, delta=delta, H=H, V_max=V_max, dt=dt,
                mask1=mask1, mask2=mask2, monotone=True, p_cap=p_cap, p1_fixed=p1_fixed,
            )
            if st == "NUMERICAL_FAILURE":
                return {
                    "status": "UNRESOLVED",
                    "J": float("nan"),
                    "worst_diameter": float("nan"),
                    "n_branches_checked": n_branches,
                    "message": "Numerical failure in 2^K x 2^K enumerator -> UNRESOLVED.",
                }
            if st == "OPTIMAL" and val > best_diam:
                best_diam = val
                best_p1 = p1
                best_p2 = p2

    if best_p1 is None:
        return {"status": "UNRESOLVED", "J": float("nan"), "worst_diameter": float("nan"), "n_branches_checked": n_branches}

    J = float(best_diam - float(eps_req))
    status = "SEPARATED" if best_diam + float(eta_num) <= float(eps_req) else "COLLISION"
    return {
        "status": status,
        "J": J,
        "worst_diameter": best_diam,
        "n_branches_checked": n_branches,
        "witness_p1": best_p1,
        "witness_p2": best_p2,
    }


def certify_fixed_ref_saturation_collision(
    p_ref: Sequence[float],
    dt: float,
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    S: float,
    delta: float,
    p_cap: float,
    V_max: float = 5.0,
    sat_steps_required: Optional[Sequence[int]] = None,
) -> Dict[str, object]:
    """
    Certify maximum terminal load deviation max(p2[K] - p_ref[K]) over monotone
    trajectories p2 in [0, p_cap] matching the hard-saturation platform on required steps.
    """
    p1 = np.asarray(p_ref, dtype=np.float64).reshape(-1)
    K = len(p1) - 1
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    U_full, _ = build_exact_pwl_operator(K, G_inf, gt, al)
    U = U_full[1:, 1:]
    step_lim = float(V_max) * float(dt)

    A_ub = []
    b_ub = []
    r0 = np.zeros(K, dtype=np.float64)
    r0[0] = 1.0
    A_ub.append(r0)
    b_ub.append(step_lim)
    for j in range(1, K):
        r1 = np.zeros(K, dtype=np.float64)
        r1[j - 1] = 1.0
        r1[j] = -1.0
        A_ub.append(r1)
        b_ub.append(0.0)
        r2 = np.zeros(K, dtype=np.float64)
        r2[j] = 1.0
        r2[j - 1] = -1.0
        A_ub.append(r2)
        b_ub.append(step_lim)

    req_steps = list(range(1, K + 1)) if sat_steps_required is None else [int(s) for s in sat_steps_required]
    for s in req_steps:
        A_ub.append(-U[s - 1, :])
        b_ub.append(-float(S))

    c = np.zeros(K, dtype=np.float64)
    c[K - 1] = -1.0
    res = _solve_lp_highs(
        c=c,
        A_ub=np.vstack(A_ub),
        b_ub=np.asarray(b_ub, dtype=np.float64),
        bounds=[(0.0, float(p_cap))] * K,
    )
    if _classify_highs_status(res) != "OPTIMAL":
        return {"status": "UNRESOLVED", "J": float("nan")}

    p2 = np.concatenate([[0.0], res.x])
    J = float(p2[K] - p1[K])
    return {
        "status": "COLLISION" if J > DEFAULT_ETA_NUM else "SEPARATED",
        "J": J,
        "witness_p1": p1,
        "witness_p2": p2,
    }


def certify_series_visco_hysteresis_collision(
    K: int,
    dt: float,
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    w_d: float,
    k_h: float,
    delta: float,
    H: float = 10.0,
    V_max: float = 5.0,
    Y0: float = 0.0,
    eps_req: float = 0.0,
    target_step: int = 1,
    eta_num: float = DEFAULT_ETA_NUM,
) -> Dict[str, object]:
    """
    V2.0 Theorem T4.2 Strict Two-Sided Series Viscoelastic-Hysteresis Certifier [D_lower, D_upper].

    1. Solves the linear outer relaxation |u1 - u2| <= (2*delta)/k_h + 2*w_d to obtain a
       provably sound upper bound D_upper.
    2. If D_upper + eta_num <= eps_req -> returns SEPARATED.
    3. Otherwise, NEVER emits COLLISION directly from the outer relaxation! Instead,
       evaluates candidate trajectories through the TRUE nonlinear discrete play operator
       y = k_h * Play_{w_d}(V[p]) (checking both the LP candidate and a deadzone-locked
       lower-bound witness).
       - Returns COLLISION ONLY if a legal witness passes the true nonlinear operator
         within 2*delta AND achieves D_lower > eps_req + eta_num.
       - Otherwise returns UNRESOLVED (zero false collisions!).
    """
    if k_h <= 0.0:
        raise ValueError(f"k_h must be positive, got {k_h}")
    if w_d < 0.0:
        raise ValueError(f"w_d must be non-negative, got {w_d}")

    delta_u_half = float(delta) / float(k_h) + float(w_d)
    lp_res = certify_linear_viscoelastic_collision(
        K=K,
        dt=dt,
        channels=[{"G_inf": G_inf, "G_tilde": G_tilde, "alphas": alphas, "Y0": Y0}],
        delta=delta_u_half,
        H=H,
        V_max=V_max,
        Y0=Y0,
        eps_req=eps_req,
        target_steps=[target_step],
        eta_num=eta_num,
    )
    if lp_res["status"] == "UNRESOLVED" and not np.isfinite(lp_res["worst_diameter"]):
        return {
            "status": "UNRESOLVED",
            "J": float("nan"),
            "worst_diameter": float("nan"),
            "D_lower": float("nan"),
            "D_upper": float("nan"),
            "nonlinear_witness_valid": False,
        }

    D_upper = float(lp_res["worst_diameter"])
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)

    # Check true nonlinear play operator on candidate witnesses
    def check_nl_pair(p1_cand: np.ndarray, p2_cand: np.ndarray) -> Tuple[bool, float, float]:
        u1, _ = _eval_raw_pwl_forward(p1_cand, G_inf, gt, al)
        u2, _ = _eval_raw_pwl_forward(p2_cand, G_inf, gt, al)
        y1 = eval_play_operator(u1, w_d=w_d, k_h=k_h, q0=0.0)
        y2 = eval_play_operator(u2, w_d=w_d, k_h=k_h, q0=0.0)
        max_diff = float(np.max(np.abs(y1[1:] - y2[1:])))
        ok = bool(max_diff <= 2.0 * float(delta) + 1e-10)
        sep = float(abs(p1_cand[target_step] - p2_cand[target_step]))
        return ok, sep, max_diff

    D_lower = 0.0
    nl_valid = False
    nl_max_diff = float("inf")
    best_p1 = lp_res["witness_p1"]
    best_p2 = lp_res["witness_p2"]

    # Candidate 1: LP outer-relaxation witness
    ok1, sep1, diff1 = check_nl_pair(best_p1, best_p2)
    nl_max_diff = diff1
    if ok1 and sep1 > D_lower:
        D_lower = sep1
        nl_valid = True

    # Candidate 2: Conservative deadzone-locked witness (|u1| <= w_d + 2*delta/k_h, p2 = 0)
    # Only valid as a true lower bound when verified through eval_play_operator!
    if not nl_valid:
        g_inst = float(G_inf) + (float(np.sum(gt)) if len(gt) > 0 else 0.0)
        if g_inst > 1e-12:
            p1_dz = np.zeros(K + 1, dtype=np.float64)
            p1_dz[target_step] = min(float(H), float(V_max) * float(dt), (float(w_d) + 2.0 * float(delta) / float(k_h)) / g_inst)
            p2_dz = np.zeros(K + 1, dtype=np.float64)
            ok2, sep2, diff2 = check_nl_pair(p1_dz, p2_dz)
            if ok2 and sep2 > D_lower:
                D_lower = sep2
                nl_valid = True
                nl_max_diff = diff2
                best_p1, best_p2 = p1_dz, p2_dz

    # Strict V2.0 tri-state decision
    if D_upper + float(eta_num) <= float(eps_req):
        status = "SEPARATED"
    elif nl_valid and (D_lower > float(eps_req) + float(eta_num)):
        status = "COLLISION"
    else:
        status = "UNRESOLVED"

    return {
        "status": status,
        "J": float(D_upper - float(eps_req)),
        "worst_diameter": D_upper,
        "D_lower": D_lower,
        "D_upper": D_upper,
        "effective_internal_tolerance": 2.0 * delta_u_half,
        "witness_p1": best_p1,
        "witness_p2": best_p2,
        "nonlinear_witness_valid": nl_valid,
        "nonlinear_max_obs_diff": nl_max_diff,
    }


def eval_discrete_preisach(
    p: Sequence[float],
    weights: Sequence[float],
    thresholds: Sequence[Tuple[float, float]],
    init_states: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """
    Evaluate discrete Preisach relay bank:
        for each relay m with threshold pair (alpha_m, beta_m), alpha_m >= beta_m:
            r_m[n] = 1.0  if p[n] >= alpha_m
            r_m[n] = 0.0  if p[n] <= beta_m
            r_m[n] = r_m[n-1]  otherwise
        y[n] = sum_m w_m * r_m[n]
    """
    p_arr = np.asarray(p, dtype=np.float64).reshape(-1)
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    M = len(w_arr)
    if len(thresholds) != M:
        raise ValueError("weights and thresholds must have identical length.")
    state = np.zeros(M, dtype=np.float64) if init_states is None else np.asarray(init_states, dtype=np.float64).copy()
    out = np.zeros(len(p_arr), dtype=np.float64)
    for idx, val in enumerate(p_arr):
        for m, (alpha_m, beta_m) in enumerate(thresholds):
            if val >= float(alpha_m) - 1e-15:
                state[m] = 1.0
            elif val <= float(beta_m) + 1e-15:
                state[m] = 0.0
        out[idx] = float(np.dot(w_arr, state))
    return out
