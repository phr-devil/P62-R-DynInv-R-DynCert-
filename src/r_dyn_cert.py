"""
R-DynCert (P62 Phase II) — System-Level Global Dynamic Collision Certifier.

Features:
1. Strict tri-state certification output:
   - SEPARATED  (J <= 0): provably no dangerous collision on legal load set P.
   - COLLISION  (J > 0):  returns a legal witness pair (p1, p2) independently checked
                          against the raw forward physical recurrence.
   - UNRESOLVED:          solver did not reach a certified optimal/infeasible status.
2. Exact multi-channel signed-Prony linear viscoelastic collision certifier
   (with unknown initial Maxwell state Y0, constant bias B0, and multiplicative
   calibration uncertainty rho).
3. Theorem T5.1 O(K^2) monotone hard-saturation branch compression (phi(u) = min(u, S))
   plus naive 2^K x 2^K enumerator for lossless equivalence verification.
4. Theorem T4.2 series viscoelastic-hysteresis deadzone H[V[p]] collision certifier.
5. Discrete Preisach relay bank forward operator for Wipe-out verification.
"""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import linprog

from r_dyn_inv_solver import (
    HIGHS_OPTIONS,
    _solve_lp_highs,
    build_exact_pwl_operator,
    compute_piecewise_linear_stiffness,
    validate_prony_positivity,
)


def _eval_raw_pwl_forward(
    p: np.ndarray,
    G_inf: float,
    G_tilde: np.ndarray,
    alphas: np.ndarray,
    s0: Optional[np.ndarray] = None,
    b0: float = 0.0,
    S: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Raw step-by-step forward physical recurrence for witness self-check."""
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
) -> Dict[str, object]:
    """
    Exact system-level global collision certifier for multi-channel linear viscoelastic
    sensor arrays over legal load set P:
        p[0] = p0_fixed,  p[n] in [p_min, H],  |p[n] - p[n-1]| <= V_max * dt
        s_{i,m}(0) in [-Y0_i, Y0_i],  b_{0,i} in [-B0_i, B0_i]
        |y_{1,i}[n] - y_{2,i}[n]| <= 2 * delta   for all i, n = 1..K.

    Under multiplicative calibration uncertainty rho in [0, 1):
        y_i[n] = (1 +/- rho) * u_i[n]
    The worst-case smallest effective stiffness scale is (1 - rho), which expands the
    collision diameter by 1 / (1 - rho).

    Computes:
        worst_diameter = max_{n in target_steps} max_{p1, p2 in P} (p1[n] - p2[n])
        J = worst_diameter - eps_req
    Tri-state output:
        SEPARATED  if J <= 0
        COLLISION  if J > 0 (with raw-forward verified witness pair p1, p2)
        UNRESOLVED if any LP fails to reach optimal status.
    """
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"rho must be in [0, 1), got {rho}")

    parsed = _parse_channels(channels, dt, K)
    n_ch = len(parsed)
    tot_m = sum(ch["M"] for ch in parsed)
    step_lim = float(V_max) * float(dt)

    # Decision variables for two trajectories:
    # [p1[0..K], p2[0..K], s1_0[0..tot_m-1], s2_0[0..tot_m-1], b1[0..C-1], b2[0..C-1]]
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

    # Slew rate constraints for both trajectories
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

    # Observation indistinguishability |(1 - rho)*(u1[n] - u2[n])| <= 2*delta for n = 1..K
    eff_scale = 1.0 - float(rho)
    m_off = 0
    for ci, ch in enumerate(parsed):
        M_i = ch["M"]
        U_p = ch["U_p"]
        U_s0 = ch["U_s0"]
        for n in range(1, K + 1):
            row = np.zeros(n_vars, dtype=np.float64)
            row[off_p1 : off_p1 + n_p] = eff_scale * U_p[n, :]
            row[off_p2 : off_p2 + n_p] = -eff_scale * U_p[n, :]
            if M_i > 0:
                row[off_s1 + m_off : off_s1 + m_off + M_i] = eff_scale * U_s0[n, :]
                row[off_s2 + m_off : off_s2 + m_off + M_i] = -eff_scale * U_s0[n, :]
            row[off_b1 + ci] = 1.0
            row[off_b2 + ci] = -1.0
            A_ub_rows.append(row)
            b_ub_vals.append(2.0 * float(delta))
            A_ub_rows.append(-row)
            b_ub_vals.append(2.0 * float(delta))
        m_off += M_i

    A_ub = np.vstack(A_ub_rows)
    b_ub = np.asarray(b_ub_vals, dtype=np.float64)
    A_eq = np.vstack(A_eq_rows) if A_eq_rows else None
    b_eq = np.asarray(b_eq_vals, dtype=np.float64) if b_eq_vals else None

    bounds: List[Tuple[Optional[float], Optional[float]]] = []
    for _ in range(2):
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
    best_diam = -np.inf
    best_step = None
    best_x = None
    per_step_diam = {}

    for n in steps:
        c = np.zeros(n_vars, dtype=np.float64)
        c[off_p1 + n] = -1.0
        c[off_p2 + n] = 1.0
        res = _solve_lp_highs(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
        if not res.success:
            return {
                "status": "UNRESOLVED",
                "J": float("nan"),
                "worst_diameter": float("nan"),
                "message": f"LP failed at step n={n}: {res.message}",
            }
        diam_n = float(-res.fun)
        per_step_diam[n] = diam_n
        if diam_n > best_diam:
            best_diam = diam_n
            best_step = n
            best_x = res.x.copy()

    J = float(best_diam - float(eps_req))
    status = "COLLISION" if J > 1e-12 else "SEPARATED"

    p1 = best_x[off_p1 : off_p1 + n_p]
    p2 = best_x[off_p2 : off_p2 + n_p]
    s1_all = best_x[off_s1 : off_s1 + tot_m]
    s2_all = best_x[off_s2 : off_s2 + tot_m]
    b1_all = best_x[off_b1 : off_b1 + n_ch]
    b2_all = best_x[off_b2 : off_b2 + n_ch]

    # Independent raw-forward check of witness pair
    max_obs_diff = 0.0
    m_off = 0
    for ci, ch in enumerate(parsed):
        M_i = ch["M"]
        _, y1 = _eval_raw_pwl_forward(
            p1, ch["G_inf"] * eff_scale, ch["G_tilde"] * eff_scale, ch["alphas"],
            s0=s1_all[m_off : m_off + M_i] * eff_scale, b0=float(b1_all[ci]),
        )
        _, y2 = _eval_raw_pwl_forward(
            p2, ch["G_inf"] * eff_scale, ch["G_tilde"] * eff_scale, ch["alphas"],
            s0=s2_all[m_off : m_off + M_i] * eff_scale, b0=float(b2_all[ci]),
        )
        max_obs_diff = max(max_obs_diff, float(np.max(np.abs(y1[1:] - y2[1:]))))
        m_off += M_i

    return {
        "status": status,
        "J": J,
        "worst_diameter": best_diam,
        "worst_step": best_step,
        "per_step_diameter": per_step_diam,
        "witness_p1": p1,
        "witness_p2": p2,
        "witness_max_obs_diff": max_obs_diff,
        "witness_valid": bool(max_obs_diff <= 2.0 * float(delta) + 1e-9),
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
    eps_req: float = 0.0,
) -> Tuple[bool, float, Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Solve collision LP for a fixed saturation active-set mask (mask1[k], mask2[k]) for k=1..K.
    Variables: p1[1..K] (0..K-1), p2[1..K] (K..2K-1), with p1[0]=p2[0]=0.
    """
    cap = float(H) if p_cap is None else min(float(H), float(p_cap))
    step_lim = float(V_max) * float(dt)
    A_ub = []
    b_ub = []

    for off in (0, K):
        # p[1] <= step_lim
        r = np.zeros(2 * K, dtype=np.float64)
        r[off] = 1.0
        A_ub.append(r)
        b_ub.append(step_lim)
        for j in range(1, K):
            # p[j] - p[j-1] <= step_lim
            r1 = np.zeros(2 * K, dtype=np.float64)
            r1[off + j] = 1.0
            r1[off + j - 1] = -1.0
            A_ub.append(r1)
            b_ub.append(step_lim)
            if monotone:
                # p[j-1] - p[j] <= 0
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
        # If both saturated: y1 = y2 = S, always within 2*delta

    A_mat = np.vstack(A_ub)
    b_vec = np.asarray(b_ub, dtype=np.float64)
    bounds = [(0.0, cap)] * (2 * K)

    best_val = -np.inf
    best_p1 = None
    best_p2 = None
    any_feas = False
    for k in range(K):
        c = np.zeros(2 * K, dtype=np.float64)
        c[k] = -1.0
        c[K + k] = 1.0
        res = _solve_lp_highs(c=c, A_ub=A_mat, b_ub=b_vec, bounds=bounds)
        if res.success:
            any_feas = True
            val = float(-res.fun)
            if val > best_val:
                best_val = val
                best_p1 = np.concatenate([[0.0], res.x[:K]])
                best_p2 = np.concatenate([[0.0], res.x[K:]])
    return any_feas, best_val, best_p1, best_p2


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
) -> Dict[str, object]:
    """
    Theorem T5.1 O(K^2) Monotone Hard-Saturation Branch Compression Certifier.
    Enumerates saturation entry times (n_sat_1, n_sat_2) in {1, ..., K+1}^2
    (where n_sat = K+1 denotes never saturating), replacing naive 2^K x 2^K enumeration.
    """
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    validate_prony_positivity(G_inf, gt)
    U_full, _ = build_exact_pwl_operator(K, G_inf, gt, al)
    U = U_full[1:, 1:]  # p[0] = 0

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
            ok, val, p1, p2 = _solve_saturation_branch_lp(
                U=U, K=K, S=S, delta=delta, H=H, V_max=V_max, dt=dt,
                mask1=mask1, mask2=mask2, monotone=True, p_cap=p_cap, eps_req=eps_req,
            )
            if ok and val > best_diam:
                best_diam = val
                best_pair = (n1, n2)
                best_p1 = p1
                best_p2 = p2

    if best_p1 is None:
        return {"status": "UNRESOLVED", "J": float("nan"), "worst_diameter": float("nan")}

    J = float(best_diam - float(eps_req))
    status = "COLLISION" if J > 1e-12 else "SEPARATED"
    _, y1 = _eval_raw_pwl_forward(best_p1, G_inf, gt, al, S=S)
    _, y2 = _eval_raw_pwl_forward(best_p2, G_inf, gt, al, S=S)
    max_obs_diff = float(np.max(np.abs(y1[1:] - y2[1:])))

    return {
        "status": status,
        "J": J,
        "worst_diameter": best_diam,
        "n_branches_checked": n_branches,
        "best_n_sat_pair": best_pair,
        "witness_p1": best_p1,
        "witness_p2": best_p2,
        "witness_max_obs_diff": max_obs_diff,
        "witness_valid": bool(max_obs_diff <= 2.0 * float(delta) + 1e-9),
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
) -> Dict[str, object]:
    """
    Naive 2^K x 2^K binary saturation-mask enumerator (for verifying lossless equivalence
    of Theorem T5.1 O(K^2) compression on small K).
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
            ok, val, p1, p2 = _solve_saturation_branch_lp(
                U=U, K=K, S=S, delta=delta, H=H, V_max=V_max, dt=dt,
                mask1=mask1, mask2=mask2, monotone=True, p_cap=p_cap, eps_req=eps_req,
            )
            if ok and val > best_diam:
                best_diam = val
                best_p1 = p1
                best_p2 = p2

    J = float(best_diam - float(eps_req))
    return {
        "status": "COLLISION" if J > 1e-12 else "SEPARATED",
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
    if not res.success:
        return {"status": "UNRESOLVED", "J": float("nan")}

    p2 = np.concatenate([[0.0], res.x])
    J = float(p2[K] - p1[K])
    return {
        "status": "COLLISION" if J > 1e-12 else "SEPARATED",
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
) -> Dict[str, object]:
    """
    Theorem T4.2 Series Viscoelastic-Hysteresis Deadzone Collision Certifier for H[V[p]].
    The hysteresis operator H is a play/backlash deadzone of half-width w_d and slope k_h.
    At a reversal, two internal viscoelastic signals u1, u2 can differ by up to
        delta_u_eff = (2 * delta) / k_h + 2 * w_d
    while producing outputs y = k_h * Play_{w_d}(u) within 2 * delta.
    """
    if k_h <= 0.0:
        raise ValueError(f"k_h must be positive, got {k_h}")
    if w_d < 0.0:
        raise ValueError(f"w_d must be non-negative, got {w_d}")

    delta_u_half = float(delta) / float(k_h) + float(w_d)
    res = certify_linear_viscoelastic_collision(
        K=K,
        dt=dt,
        channels=[{"G_inf": G_inf, "G_tilde": G_tilde, "alphas": alphas, "Y0": Y0}],
        delta=delta_u_half,
        H=H,
        V_max=V_max,
        Y0=Y0,
        eps_req=eps_req,
        target_steps=[target_step],
    )
    res["effective_internal_tolerance"] = 2.0 * delta_u_half
    return res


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
