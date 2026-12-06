"""
R-DynInv Solver (P62 Stage 1) — Robust Dynamic Inversion via Sparse State-Space HiGHS LP
with Signed (Positive / Negative) Prony Viscoelastic Modal Decomposition,
Unknown Initial Memory State Joint Estimation, and Explicit ABSTAIN Certification.

Physical Isolation Notice:
- This module performs LP assembly, Prony modal identification, minimax point inversion,
  and certified worst-case outer-enclosure computation.
- Independent verification MUST be performed exclusively via `src/verify_dyn_inv.py`,
  `src/verify_stage1_real_audit.py`, or `src/verify_fem_enclosure.py`, which share NO
  forward-operator or LP-assembly code with this module.
"""

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

HIGHS_OPTIONS = {
    "primal_feasibility_tolerance": 1e-10,
    "dual_feasibility_tolerance": 1e-10,
    "ipm_optimality_tolerance": 1e-12,
}


def _solve_lp_highs(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None):
    res = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs-ds",
        options=HIGHS_OPTIONS,
    )
    if not res.success and res.status not in (2,):  # status 2 = provably infeasible
        res = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options=HIGHS_OPTIONS,
        )
    if not res.success and res.status not in (2,):
        # Fallback disabling HiGHS presolve (avoids presolve Status 0 on long bidiagonal state-space chains)
        res = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs-ds",
            options={**HIGHS_OPTIONS, "presolve": False},
        )
    if not res.success and res.status not in (2,):
        res = linprog(
            c=c,
            A_ub=A_ub,
            b_ub=b_ub,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={"presolve": False},
        )
    return res


def build_prony_mode_matrix(n_steps: int, dt: float, tau: float) -> np.ndarray:
    """
    Build causal N x N lower-triangular discrete Prony filter matrix H_m for tau > 0:
        z_m[k] = alpha * z_m[k-1] + (1 - alpha) * p[k],  alpha = exp(-dt / tau), z_m[-1] = 0.
    """
    if tau <= 0.0:
        raise ValueError(f"Prony tau must be positive, got {tau}")
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    alpha = float(np.exp(-dt / tau))
    one_minus_a = 1.0 - alpha
    idx = np.arange(n_steps)
    diff = idx[:, None] - idx[None, :]
    H = np.zeros((n_steps, n_steps), dtype=np.float64)
    mask = diff >= 0
    H[mask] = (alpha ** diff[mask]) * one_minus_a
    return H


def _prony_filter_vec(p: np.ndarray, dt: float, tau: float, z_init: float = 0.0) -> np.ndarray:
    """O(N) causal Prony filtering for large trajectories without forming N x N dense matrices."""
    p_vec = np.asarray(p, dtype=np.float64).reshape(-1)
    alpha = float(np.exp(-dt / float(tau)))
    one_minus_a = 1.0 - alpha
    out = np.empty(len(p_vec), dtype=np.float64)
    z = float(z_init)
    for k in range(len(p_vec)):
        z = alpha * z + one_minus_a * p_vec[k]
        out[k] = z
    return out


def build_signed_prony_design_matrix(
    p: np.ndarray,
    dt: float,
    taus: Sequence[float],
    include_bias: bool = True,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """
    Assemble LP identification design matrix Phi with explicit concatenation of
    static term, POSITIVE Prony mode columns (+H_m p), NEGATIVE Prony mode columns (-H_m p),
    and optional constant bias column:

        Phi = [ p,  +H_1 p, ..., +H_M p,  -H_1 p, ..., -H_M p,  (1) ]
    """
    p_vec = np.asarray(p, dtype=np.float64).reshape(-1)
    n_steps = len(p_vec)
    m_modes = len(taus)

    pos_cols = []
    neg_cols = []
    for tau in taus:
        resp = _prony_filter_vec(p_vec, dt, float(tau), z_init=0.0)
        pos_cols.append(resp[:, None])
        neg_cols.append((-resp)[:, None])

    blocks = [p_vec[:, None]]
    if m_modes > 0:
        blocks.extend(pos_cols)
        blocks.extend(neg_cols)
    if include_bias:
        blocks.append(np.ones((n_steps, 1), dtype=np.float64))

    Phi = np.hstack(blocks)
    expected_cols = 1 + 2 * m_modes + (1 if include_bias else 0)
    assert Phi.shape == (n_steps, expected_cols)
    meta = {
        "n_rows": n_steps,
        "n_cols": expected_cols,
        "n_modes": m_modes,
        "col_layout": {
            "static_g0": [0],
            "pos_prony_cols": list(range(1, 1 + m_modes)),
            "neg_prony_cols": list(range(1 + m_modes, 1 + 2 * m_modes)),
            "bias_col": [1 + 2 * m_modes] if include_bias else [],
        },
    }
    return Phi, meta


def fit_prony_channel_lp(
    p_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    dt: float,
    taus: Sequence[float],
    l1_reg: float = 1e-6,
    include_bias: bool = True,
    max_rows_per_traj: Optional[int] = None,
) -> Dict[str, object]:
    """
    Identify signed Prony channel parameters (g0, g_pos >= 0, g_neg >= 0, bias)
    minimizing minimax residual r + l1_reg * sum(g_pos + g_neg) via HiGHS LP.
    """
    assert len(p_list) == len(y_list) and len(p_list) > 0
    m_modes = len(taus)
    Phi_blocks = []
    y_blocks = []
    for p_arr, y_arr in zip(p_list, y_list):
        Phi_i, _ = build_signed_prony_design_matrix(p_arr, dt, taus, include_bias=include_bias)
        y_i = np.asarray(y_arr, dtype=np.float64).reshape(-1)
        if max_rows_per_traj is not None and len(y_i) > max_rows_per_traj:
            idx = np.linspace(0, len(y_i) - 1, max_rows_per_traj, dtype=int)
            Phi_i = Phi_i[idx]
            y_i = y_i[idx]
        Phi_blocks.append(Phi_i)
        y_blocks.append(y_i)

    Phi = np.vstack(Phi_blocks)
    y = np.concatenate(y_blocks)
    n_tot, n_theta = Phi.shape

    c = np.zeros(n_theta + 1, dtype=np.float64)
    c[-1] = 1.0
    if m_modes > 0 and l1_reg > 0.0:
        c[1 : 1 + 2 * m_modes] = l1_reg

    Phi_sp = sparse.csc_matrix(Phi)
    minus_one = sparse.csc_matrix(-np.ones((n_tot, 1), dtype=np.float64))
    A_ub = sparse.bmat([[Phi_sp, minus_one], [-Phi_sp, minus_one]], format="csc")
    b_ub = np.concatenate([y, -y])

    bounds: List[Tuple[Optional[float], Optional[float]]] = [(None, None)]
    for _ in range(2 * m_modes):
        bounds.append((0.0, None))
    if include_bias:
        bounds.append((None, None))
    bounds.append((0.0, None))

    res = _solve_lp_highs(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds)
    if not res.success:
        raise RuntimeError(f"fit_prony_channel_lp HiGHS failed: {res.message}")

    theta = res.x[:n_theta]
    g0 = float(theta[0])
    g_signed = theta[1 : 1 + m_modes] - theta[1 + m_modes : 1 + 2 * m_modes]
    g_pos = np.maximum(g_signed, 0.0)
    g_neg = np.maximum(-g_signed, 0.0)
    bias = float(theta[-1]) if include_bias else 0.0

    # Evaluate exact full-sequence infinity residual across all supplied trajectories
    max_res = 0.0
    for p_arr, y_arr in zip(p_list, y_list):
        Phi_full, _ = build_signed_prony_design_matrix(p_arr, dt, taus, include_bias=include_bias)
        theta_canon = np.concatenate([[g0], g_pos, g_neg, [bias] if include_bias else []])
        pred = Phi_full @ theta_canon
        max_res = max(max_res, float(np.max(np.abs(pred - np.asarray(y_arr, dtype=np.float64).reshape(-1)))))

    return {
        "g0": g0,
        "g_pos": g_pos,
        "g_neg": g_neg,
        "g_signed": g_signed,
        "bias": bias,
        "r_inf_fit": max_res,
        "r_inf_fit_lp": float(res.x[-1]),
        "design_shape": list(Phi.shape),
        "highs_status": int(res.status),
        "highs_message": str(res.message),
    }


def build_forward_operators(
    n_steps: int,
    dt: float,
    taus: Sequence[float],
    g0: float,
    g_pos: Sequence[float],
    g_neg: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Dense causal forward operator A (N x N) and initial-state operator B_init (N x M)."""
    m_modes = len(taus)
    g_pos_arr = np.asarray(g_pos, dtype=np.float64)
    g_neg_arr = np.asarray(g_neg, dtype=np.float64)
    A = float(g0) * np.eye(n_steps, dtype=np.float64)
    B_init = np.zeros((n_steps, m_modes), dtype=np.float64)
    k_idx = np.arange(1, n_steps + 1, dtype=np.float64)
    for m, tau in enumerate(taus):
        w_m = float(g_pos_arr[m] - g_neg_arr[m])
        H_m = build_prony_mode_matrix(n_steps, dt, float(tau))
        A += w_m * H_m
        alpha_m = float(np.exp(-dt / float(tau)))
        B_init[:, m] = w_m * (alpha_m ** k_idx)
    return A, B_init


def _build_sparse_statespace_matrices(
    n_steps: int,
    dt: float,
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
) -> Tuple[sparse.csc_matrix, sparse.csc_matrix, np.ndarray, int]:
    """
    Exact O(N) sparse state-space representation of the causal Prony dynamics:
    Variables x = [ p[0..N-1],  z_0[0..N-1], ..., z_{M-1}[0..N-1],  z_init[0..M-1] ]
    Total state vars = N + M*N + M.

    Equality constraints (M * N rows):
        z_m[0] - alpha_m * z_init[m] - (1 - alpha_m) * p[0] = 0
        z_m[k] - alpha_m * z_m[k-1] - (1 - alpha_m) * p[k] = 0   (k = 1..N-1)

    Observation matrix C_obs ((C*N) x n_vars):
        (C_obs @ x)[c, k] + b_c = g0_c * p[k] + sum_m (g_pos_{c,m} - g_neg_{c,m}) * z_m[k] + b_c
    """
    m_modes = len(taus)
    n_ch = len(channels)
    n_vars = n_steps + m_modes * n_steps + m_modes

    # 1. Equality constraints A_eq @ x = 0
    eq_rows = []
    eq_cols = []
    eq_vals = []
    row_offset = 0
    for m, tau in enumerate(taus):
        alpha = float(np.exp(-dt / float(tau)))
        oma = 1.0 - alpha
        z_off = n_steps + m * n_steps
        z0_col = n_steps + m_modes * n_steps + m

        ks = np.arange(n_steps)
        # +1 * z_m[k]
        eq_rows.append(row_offset + ks)
        eq_cols.append(z_off + ks)
        eq_vals.append(np.ones(n_steps, dtype=np.float64))
        # -(1 - alpha) * p[k]
        eq_rows.append(row_offset + ks)
        eq_cols.append(ks)
        eq_vals.append(np.full(n_steps, -oma, dtype=np.float64))
        # -alpha * z_init[m] at k=0
        eq_rows.append(np.array([row_offset], dtype=int))
        eq_cols.append(np.array([z0_col], dtype=int))
        eq_vals.append(np.array([-alpha], dtype=np.float64))
        # -alpha * z_m[k-1] at k=1..N-1
        if n_steps > 1:
            eq_rows.append(row_offset + ks[1:])
            eq_cols.append(z_off + ks[:-1])
            eq_vals.append(np.full(n_steps - 1, -alpha, dtype=np.float64))
        row_offset += n_steps

    if m_modes > 0:
        A_eq = sparse.csc_matrix(
            (np.concatenate(eq_vals), (np.concatenate(eq_rows), np.concatenate(eq_cols))),
            shape=(m_modes * n_steps, n_vars),
        )
    else:
        A_eq = sparse.csc_matrix((0, n_vars))

    # 2. Observation matrix C_obs
    obs_rows = []
    obs_cols = []
    obs_vals = []
    b_stack = np.zeros(n_ch * n_steps, dtype=np.float64)
    ks = np.arange(n_steps)
    for c_idx, ch in enumerate(channels):
        r0 = c_idx * n_steps
        g0 = float(ch["g0"])
        g_pos = np.asarray(ch["g_pos"], dtype=np.float64)
        g_neg = np.asarray(ch["g_neg"], dtype=np.float64)
        w = g_pos - g_neg
        b_stack[r0 : r0 + n_steps] = float(ch.get("bias", 0.0))

        if abs(g0) > 0.0:
            obs_rows.append(r0 + ks)
            obs_cols.append(ks)
            obs_vals.append(np.full(n_steps, g0, dtype=np.float64))
        for m in range(m_modes):
            if abs(w[m]) > 0.0:
                z_off = n_steps + m * n_steps
                obs_rows.append(r0 + ks)
                obs_cols.append(z_off + ks)
                obs_vals.append(np.full(n_steps, w[m], dtype=np.float64))

    C_obs = sparse.csc_matrix(
        (np.concatenate(obs_vals), (np.concatenate(obs_rows), np.concatenate(obs_cols))),
        shape=(n_ch * n_steps, n_vars),
    )
    return A_eq, C_obs, b_stack, n_vars


def _filter_active_modes(
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
    tol: float = 1e-14,
) -> Tuple[List[int], List[float], List[Dict[str, object]]]:
    """
    Prune Prony modes whose signed weight is identically zero across all channels.
    Mathematically exact: zero-weight modes do not enter any observation constraint.
    Prevents dual-simplex degeneracy in HiGHS.
    """
    m_modes = len(taus)
    active = []
    for m in range(m_modes):
        max_w = max(
            abs(float(ch["g_pos"][m]) - float(ch["g_neg"][m]))
            for ch in channels
        )
        if max_w > tol:
            active.append(m)
    active_taus = [float(taus[m]) for m in active]
    active_channels = []
    for ch in channels:
        active_channels.append({
            "g0": float(ch["g0"]),
            "g_pos": [float(ch["g_pos"][m]) for m in active],
            "g_neg": [float(ch["g_neg"][m]) for m in active],
            "bias": float(ch.get("bias", 0.0)),
        })
    return active, active_taus, active_channels


def solve_r_dyn_inv_point_lp(
    y_meas: np.ndarray,
    dt: float,
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
    p_bounds: Tuple[Optional[float], Optional[float]] = (None, None),
    z0_bounds: Tuple[Optional[float], Optional[float]] = (0.0, 0.0),
    channel_weights: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    """
    Solve exact Sparse State-Space HiGHS Chebyshev minimax point inversion LP:
        min_{p, z, z0, r >= 0} r
        s.t. z_m[k] = alpha_m z_m[k-1] + (1-alpha_m) p[k]
             |w_c * (y_fwd[c,k] - y_meas[c,k])| <= r
    """
    Y = np.asarray(y_meas, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch, n_steps = Y.shape
    m_total = len(taus)
    assert n_ch == len(channels)

    active_idx, act_taus, act_channels = _filter_active_modes(taus, channels)
    m_modes = len(act_taus)

    A_eq_base, C_obs, b_stack, n_state_vars = _build_sparse_statespace_matrices(n_steps, dt, act_taus, act_channels)
    y_vec = Y.reshape(-1)
    rhs = y_vec - b_stack
    n_obs = n_ch * n_steps

    if channel_weights is None:
        w_vec = np.ones(n_obs, dtype=np.float64)
    else:
        w_vec = np.repeat(np.asarray(channel_weights, dtype=np.float64), n_steps)

    W = sparse.diags(w_vec, format="csc")
    WC = W @ C_obs
    wrhs = w_vec * rhs

    # Augment with scalar variable r at last index
    c = np.zeros(n_state_vars + 1, dtype=np.float64)
    c[-1] = 1.0
    minus_one = sparse.csc_matrix(-np.ones((n_obs, 1), dtype=np.float64))
    A_ub = sparse.bmat([[WC, minus_one], [-WC, minus_one]], format="csc")
    b_ub = np.concatenate([wrhs, -wrhs])

    if m_modes > 0:
        A_eq = sparse.hstack([A_eq_base, sparse.csc_matrix((A_eq_base.shape[0], 1))], format="csc")
        b_eq = np.zeros(A_eq.shape[0], dtype=np.float64)
    else:
        A_eq, b_eq = None, None

    # Bounds: p in p_bounds, z_m[k] free (determined by equality), z_init in z0_bounds, r >= 0
    bounds = (
        [p_bounds] * n_steps
        + [(None, None)] * (m_modes * n_steps)
        + [z0_bounds] * m_modes
        + [(0.0, None)]
    )

    res = _solve_lp_highs(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
    if not res.success:
        raise RuntimeError(f"solve_r_dyn_inv_point_lp HiGHS failed: {res.message}")

    x_state = res.x[:n_state_vars]
    p_hat = x_state[:n_steps].copy()
    z0_act = x_state[n_steps + m_modes * n_steps : n_state_vars].copy()
    z0_hat = np.zeros(m_total, dtype=np.float64)
    for loc_i, orig_m in enumerate(active_idx):
        z0_hat[orig_m] = z0_act[loc_i]
    r_star_lp = float(res.x[-1])

    # Exact unweighted & weighted primal residuals
    raw_res = np.abs(C_obs @ x_state - rhs).reshape(n_ch, n_steps)
    r_eval_weighted = float(np.max(np.abs(WC @ x_state - wrhs)))
    per_ch_max_res = [float(np.max(raw_res[ci])) for ci in range(n_ch)]

    return {
        "p_hat": p_hat,
        "z0_hat": z0_hat,
        "r_star": r_eval_weighted,
        "r_star_lp": r_star_lp,
        "per_channel_max_res": per_ch_max_res,
        "lp_primal_slack": abs(r_eval_weighted - r_star_lp),
        "n_state_vars": n_state_vars,
        "highs_status": int(res.status),
        "highs_message": str(res.message),
    }


def solve_r_dyn_inv_enclosure_lp(
    y_meas: np.ndarray,
    dt: float,
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
    delta_per_channel: Sequence[float],
    p_bounds: Tuple[Optional[float], Optional[float]] = (None, None),
    z0_bounds: Tuple[Optional[float], Optional[float]] = (0.0, 0.0),
    eval_indices: Optional[Sequence[int]] = None,
    allow_abstain: bool = False,
    causal_window: Optional[int] = None,
) -> Dict[str, object]:
    """
    Compute certified outer enclosure [p_lb[k], p_ub[k]] via Sparse State-Space HiGHS LP
    under bounded channel residual envelope:
        -delta_c <= (y_fwd[c, t] - y_meas[c, t]) <= +delta_c,   for all c, t
        p_lb_dom <= p[t] <= p_ub_dom,   z0_lb <= z0[m] <= z0_ub.

    ABSTAIN Semantics:
    - Computes weighted minimax residual ratio rho = max_c (r_c / delta_c).
    - If rho > 1.0 + 1e-9 (the physical observation trajectory lies outside the certified
      fidelity polytope):
        * If `allow_abstain=True`, returns `abstained=True` cleanly (refusing to emit a
          false certificate!) alongside `p_hat`, `z0_hat`, `r_star`, and `max_delta_ratio`.
        * If `allow_abstain=False`, raises RuntimeError.

    Causal Windowed Outer Relaxation (`causal_window=W`):
    - For very long trajectories (e.g. N > 1000), setting `causal_window=W` computes a
      strictly causal sound outer enclosure at each k by solving the sparse LP over
      window [max(0, k-W+1), k] with unknown window-entry state z_init in z0_bounds.
      Because dropping constraints outside the window only enlarges the feasible set,
      the resulting [p_lb[k], p_ub[k]] is a mathematically guaranteed outer bound of the
      full-horizon LP enclosure whenever the full trajectory is feasible.
    """
    Y = np.asarray(y_meas, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch, n_steps = Y.shape
    m_modes = len(taus)
    deltas = np.asarray(delta_per_channel, dtype=np.float64)
    assert n_ch == len(channels) == len(deltas)
    assert np.all(deltas > 0.0)

    # When causal_window is active, enforce STRICT online causality (L01 & L02):
    # - NEVER pre-peek at future frames via global full-trajectory feasibility LP.
    # - At window entry s > 0, use the reachable state envelope [min(z0_lo, p_lo), max(z0_hi, p_hi)]
    #   because z_m[s-1] is a convex combination of z0 and p[0..s-1] (avoids pinning z_m[s-1] to z0_bounds!).
    indices = list(range(n_steps)) if eval_indices is None else [int(i) for i in eval_indices]
    p_lb = np.full(n_steps, np.nan, dtype=np.float64)
    p_ub = np.full(n_steps, np.nan, dtype=np.float64)
    _, act_taus, act_channels = _filter_active_modes(taus, channels)
    m_act = len(act_taus)

    if causal_window is not None and causal_window < n_steps:
        cache = {}
        W_max = int(causal_window)
        n_lp_solved = 0
        abstain_frames = np.zeros(n_steps, dtype=bool)
        # Reachable state box at s > 0: convex hull of z0_bounds and p_bounds
        def _reach_bound(zb, pb):
            lo = None if (zb[0] is None or pb[0] is None) else min(float(zb[0]), float(pb[0]))
            hi = None if (zb[1] is None or pb[1] is None) else max(float(zb[1]), float(pb[1]))
            return (lo, hi)
        z_reach_bounds = _reach_bound(z0_bounds, p_bounds)

        for k in indices:
            s = max(0, k - W_max + 1)
            wlen = k - s + 1
            z_entry_b = z0_bounds if s == 0 else z_reach_bounds
            ckey = (wlen, s == 0)
            if ckey not in cache:
                A_eq_w, C_obs_w, b_w, n_vars_w = _build_sparse_statespace_matrices(wlen, dt, act_taus, act_channels)
                A_ub_w = sparse.vstack([C_obs_w, -C_obs_w], format="csc")
                b_eq_w = np.zeros(A_eq_w.shape[0], dtype=np.float64) if m_act > 0 else None
                A_eq_use = A_eq_w if m_act > 0 else None
                delta_w = np.repeat(deltas, wlen)
                bounds_w = [p_bounds] * wlen + [(None, None)] * (m_act * wlen) + [z_entry_b] * m_act
                cache[ckey] = (A_eq_use, b_eq_w, A_ub_w, b_w, delta_w, bounds_w, n_vars_w)
            A_eq_use, b_eq_w, A_ub_w, b_w, delta_w, bounds_w, n_vars_w = cache[ckey]

            rhs_w = Y[:, s : k + 1].reshape(-1) - b_w
            b_ub_w = np.concatenate([rhs_w + delta_w, -rhs_w + delta_w])
            target_idx = wlen - 1

            c_min = np.zeros(n_vars_w, dtype=np.float64)
            c_min[target_idx] = 1.0
            r_min = _solve_lp_highs(c=c_min, A_ub=A_ub_w, b_ub=b_ub_w, A_eq=A_eq_use, b_eq=b_eq_w, bounds=bounds_w)
            n_lp_solved += 1
            if not r_min.success:
                if allow_abstain:
                    abstain_frames[k] = True
                    continue
                raise RuntimeError(f"Windowed enclosure min LP failed at k={k}: {r_min.message}")

            c_max = np.zeros(n_vars_w, dtype=np.float64)
            c_max[target_idx] = -1.0
            r_max = _solve_lp_highs(c=c_max, A_ub=A_ub_w, b_ub=b_ub_w, A_eq=A_eq_use, b_eq=b_eq_w, bounds=bounds_w)
            n_lp_solved += 1
            if not r_max.success:
                if allow_abstain:
                    abstain_frames[k] = True
                    continue
                raise RuntimeError(f"Windowed enclosure max LP failed at k={k}: {r_max.message}")

            p_lb[k] = float(r_min.fun)
            p_ub[k] = float(-r_max.fun)

        any_abst = bool(np.any(abstain_frames[indices]))
        return {
            "abstained": bool(np.all(abstain_frames[indices])),
            "abstain_frames": abstain_frames,
            "abstain_reason": "Online causal window infeasible on one or more frames" if any_abst else None,
            "max_delta_ratio": float("nan"),
            "p_hat": 0.5 * (p_lb + p_ub),
            "z0_hat": np.zeros(m_modes, dtype=np.float64),
            "r_star": float("nan"),
            "r_star_lp": float("nan"),
            "lp_primal_slack": 0.0,
            "p_lb": p_lb,
            "p_ub": p_ub,
            "eval_indices": indices,
            "n_lp_solved": n_lp_solved,
            "causal_window": causal_window,
            "delta_per_channel": deltas.tolist(),
        }

    # Full-horizon (non-windowed) mode
    point_res = solve_r_dyn_inv_point_lp(
        y_meas=Y, dt=dt, taus=taus, channels=channels,
        p_bounds=p_bounds, z0_bounds=z0_bounds, channel_weights=None,
    )
    feas_res = solve_r_dyn_inv_point_lp(
        y_meas=Y, dt=dt, taus=taus, channels=channels,
        p_bounds=p_bounds, z0_bounds=z0_bounds, channel_weights=(1.0 / deltas),
    )
    max_delta_ratio = float(feas_res["r_star"])

    if max_delta_ratio > 1.0 + 1e-8:
        if allow_abstain:
            return {
                "abstained": True,
                "abstain_reason": f"Observation violates certified fidelity envelope: max_c(res_c/delta_c)={max_delta_ratio:.4f} > 1.0",
                "max_delta_ratio": max_delta_ratio,
                "p_hat": feas_res["p_hat"],
                "z0_hat": feas_res["z0_hat"],
                "r_star": point_res["r_star"],
                "r_star_lp": point_res["r_star_lp"],
                "lp_primal_slack": point_res["lp_primal_slack"],
                "p_lb": np.full(n_steps, np.nan, dtype=np.float64),
                "p_ub": np.full(n_steps, np.nan, dtype=np.float64),
                "eval_indices": [],
                "n_lp_solved": 2,
                "delta_per_channel": deltas.tolist(),
            }
        raise RuntimeError(f"Enclosure LP infeasible: max_c(res_c/delta_c)={max_delta_ratio:.6f} > 1.0")

    n_lp_solved = 2
    A_eq, C_obs, b_stack, n_vars = _build_sparse_statespace_matrices(n_steps, dt, act_taus, act_channels)
    rhs = Y.reshape(-1) - b_stack
    delta_vec = np.repeat(deltas, n_steps)
    A_ub = sparse.vstack([C_obs, -C_obs], format="csc")
    b_ub = np.concatenate([rhs + delta_vec, -rhs + delta_vec])
    b_eq = np.zeros(A_eq.shape[0], dtype=np.float64) if m_act > 0 else None
    A_eq_use = A_eq if m_act > 0 else None
    bounds = [p_bounds] * n_steps + [(None, None)] * (m_act * n_steps) + [z0_bounds] * m_act

    for k in indices:
        c_min = np.zeros(n_vars, dtype=np.float64)
        c_min[k] = 1.0
        r_min = _solve_lp_highs(c=c_min, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq_use, b_eq=b_eq, bounds=bounds)
        if not r_min.success:
            raise RuntimeError(f"Full-horizon enclosure min LP failed at k={k}: {r_min.message}")
        p_lb[k] = float(r_min.fun)

        c_max = np.zeros(n_vars, dtype=np.float64)
        c_max[k] = -1.0
        r_max = _solve_lp_highs(c=c_max, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq_use, b_eq=b_eq, bounds=bounds)
        if not r_max.success:
            raise RuntimeError(f"Full-horizon enclosure max LP failed at k={k}: {r_max.message}")
        p_ub[k] = float(-r_max.fun)
        n_lp_solved += 2

    return {
        "abstained": False,
        "abstain_reason": None,
        "max_delta_ratio": max_delta_ratio,
        "p_hat": point_res["p_hat"],
        "z0_hat": point_res["z0_hat"],
        "r_star": point_res["r_star"],
        "r_star_lp": point_res["r_star_lp"],
        "lp_primal_slack": point_res["lp_primal_slack"],
        "p_lb": p_lb,
        "p_ub": p_ub,
        "eval_indices": indices,
        "n_lp_solved": n_lp_solved,
        "causal_window": causal_window,
        "delta_per_channel": deltas.tolist(),
    }


# =============================================================================
# Phase II Extensions: Exact Piecewise-Linear Integration Kernel, Unknown
# Initial Memory & Blind Start, Augmented Uncertainty Tube (Thm 2.1 & T5.2),
# Hard-Saturation Active-Set Mask, and Width-Based Safe ABSTAIN
# =============================================================================


def compute_piecewise_linear_stiffness(
    G_k: Sequence[float],
    tau_k: Sequence[float],
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute exact piecewise-linear load integration step stiffness and decay factors:
        alpha_k   = exp(-dt / tau_k)
        G_tilde_k = (G_k * tau_k / dt) * (1 - alpha_k)
    """
    if dt <= 0.0:
        raise ValueError(f"dt must be positive, got {dt}")
    G_arr = np.asarray(G_k, dtype=np.float64)
    tau_arr = np.asarray(tau_k, dtype=np.float64)
    if np.any(tau_arr <= 0.0):
        raise ValueError("All relaxation times tau_k must be strictly positive.")
    alphas = np.exp(-dt / tau_arr)
    G_tilde = (G_arr * tau_arr / dt) * (1.0 - alphas)
    return G_tilde, alphas


def validate_prony_positivity(
    G_inf: float,
    G_tilde: Sequence[float],
    G_k: Optional[Sequence[float]] = None,
    tol: float = 1e-12,
) -> Dict[str, object]:
    """
    Validate static positive-definiteness (G_inf + sum_k G_k > 0) and
    instantaneous discrete positive-definiteness (G_inf + sum_k G_tilde_k > 0).
    Supports signed (positive / negative) Prony weights.
    """
    gt_sum = float(np.sum(np.asarray(G_tilde, dtype=np.float64))) if len(G_tilde) > 0 else 0.0
    g_inst = float(G_inf) + gt_sum
    if g_inst <= tol:
        raise ValueError(
            f"Instantaneous discrete stiffness must be positive: G_inf + sum(G_tilde) = {g_inst:.6e} <= 0"
        )
    g_static = None
    if G_k is not None:
        gk_sum = float(np.sum(np.asarray(G_k, dtype=np.float64))) if len(G_k) > 0 else 0.0
        g_static = float(G_inf) + gk_sum
        if g_static <= tol:
            raise ValueError(
                f"Static modulus must be positive: G_inf + sum(G_k) = {g_static:.6e} <= 0"
            )
    return {
        "static_modulus": g_static,
        "instantaneous_stiffness": g_inst,
        "valid": True,
    }


def compute_calibration_envelope(
    rho: float,
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    H: float,
    V_max: float,
    dt: float,
    n_steps: int,
    Y0: object = 0.0,
    B0: float = 0.0,
) -> np.ndarray:
    """
    Theorem 2.1 & T5.2 augmented calibration-error envelope Delta_cal(rho, n) for n = 0..n_steps:
        Delta_cal(rho, n) = rho * [
            |G_inf| * H
            + sum_k |G_tilde_k| * min(2*H, V_max*dt*(1 - alpha_k^n)/(1 - alpha_k))
            + sum_k Y0_k * alpha_k^n
            + B0
        ]
    Includes the V2.0 amplification term rho * (sum_k Y0_k * alpha_k^n + B0) for unknown
    initial Maxwell memory and baseline bias.
    """
    if rho < 0.0:
        raise ValueError(f"rho must be non-negative, got {rho}")
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    M = len(gt)
    if Y0 is None:
        y0_vec = np.zeros(M, dtype=np.float64)
    elif isinstance(Y0, (list, tuple, np.ndarray)):
        y0_vec = np.array([0.0 if v is None else abs(float(v)) for v in Y0], dtype=np.float64)
    else:
        y0_vec = np.full(M, abs(float(Y0)), dtype=np.float64)
    b0_abs = abs(float(B0))

    out = np.zeros(n_steps + 1, dtype=np.float64)
    if rho == 0.0:
        return out
    for n in range(n_steps + 1):
        acc = abs(float(G_inf)) * float(H) + b0_abs
        for m, (g_k, a_k) in enumerate(zip(gt, al)):
            if n == 0:
                geo = 0.0
            elif abs(1.0 - a_k) < 1e-14:
                geo = float(n)
            else:
                geo = (1.0 - (a_k ** n)) / (1.0 - a_k)
            acc += abs(float(g_k)) * min(2.0 * float(H), float(V_max) * float(dt) * geo)
            acc += float(y0_vec[m]) * float(a_k ** n)
        out[n] = float(rho) * acc
    return out


def build_exact_pwl_operator(
    K: int,
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build exact piecewise-linear Boltzmann forward matrices for n = 0..K:
        s_m[n] = alpha_m * s_m[n-1] + G_tilde_m * (p[n] - p[n-1]),  n = 1..K
        u[n]   = G_inf * p[n] + sum_m s_m[n]

    Returns:
        U_p  ((K+1) x (K+1)): maps p[0..K] -> u[0..K] with s[0] = 0
        U_s0 ((K+1) x M):     maps s_m[0] -> contribution to u[0..K] (alpha_m^n)
    """
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    M = len(gt)
    U_p = np.zeros((K + 1, K + 1), dtype=np.float64)
    U_s0 = np.zeros((K + 1, M), dtype=np.float64)

    for n in range(K + 1):
        U_p[n, n] += float(G_inf)
        for m in range(M):
            U_s0[n, m] = float(al[m] ** n)
            for j in range(1, n + 1):
                coeff = float(gt[m] * (al[m] ** (n - j)))
                U_p[n, j] += coeff
                U_p[n, j - 1] -= coeff
    return U_p, U_s0


def solve_pwl_set_inversion_lp(
    K: int,
    dt: float,
    channels: Sequence[Dict[str, object]],
    y_obs: np.ndarray,
    delta: float = 0.0,
    H: float = 10.0,
    V_max: float = 5.0,
    p_min: float = 0.0,
    p0_fixed: Optional[float] = 0.0,
    k_start: int = 1,
    rho: float = 0.0,
    delta_rom: Optional[np.ndarray] = None,
    theta_abstain: Optional[float] = None,
    full_scale: Optional[float] = None,
    eval_steps: Optional[Sequence[int]] = None,
    use_multiplicative_rho: bool = False,
) -> Dict[str, object]:
    """
    Observation-level banded LP dynamic set inversion using the exact piecewise-linear
    integration kernel:
        s_{i,m}[n] = alpha_{i,m} * s_{i,m}[n-1] + G_tilde_{i,m} * (p[n] - p[n-1])
        u_i[n]     = G_inf_i * p[n] + sum_m s_{i,m}[n] + b_{0,i}

    Features:
    - Multi-channel, signed Prony modes with automatic positivity validation.
    - Unknown constant baseline bias b_{0,i} in [-B0_i, B0_i] and decaying Maxwell
      internal state s_{i,m}(0) in [-Y0_{i,m}, Y0_{i,m}] (pass Y0=None for unbounded
      coupled initial state when k_start=0).
    - Arbitrary blind-start observation step k_start >= 0 (y_obs has shape (C, K+1-k_start)
      or (K+1-k_start,) for single channel).
    - Augmented uncertainty tube delta_total[i, n] = delta_i + Delta_cal(rho, n) + Delta_rom[n].
    - Hard-saturation active-set mask: when y_i[n] >= S_i - delta_total[i, n], relaxes
      upper bound and enforces one-sided lower bound u_i[n] >= S_i - delta_total[i, n].
    - Width-based ABSTAIN flag when (p_ub[n] - p_lb[n]) / FS > theta_abstain.
    """
    Y = np.asarray(y_obs, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch = len(channels)
    obs_len = K + 1 - k_start
    if Y.shape != (n_ch, obs_len):
        raise ValueError(f"Expected y_obs shape {(n_ch, obs_len)}, got {Y.shape}")

    # Validate positivity and build per-channel operators
    ch_ops = []
    total_s0 = 0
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
        d_ch = float(ch.get("delta", delta))
        rho_ch = float(ch.get("rho", rho))
        d_cal = compute_calibration_envelope(
            rho_ch, G_inf, gt, al, H, V_max, dt, K,
            Y0=ch.get("Y0", 0.0), B0=float(ch.get("B0", 0.0)),
        )
        if delta_rom is not None:
            d_rom = np.asarray(delta_rom, dtype=np.float64)
            if d_rom.ndim == 1:
                d_rom_ch = d_rom
            else:
                d_rom_ch = d_rom[len(ch_ops)]
        else:
            d_rom_ch = np.zeros(K + 1, dtype=np.float64)
        d_tot = d_ch + (np.zeros(K + 1) if use_multiplicative_rho else d_cal) + d_rom_ch
        ch_ops.append({
            "G_inf": G_inf,
            "G_tilde": gt,
            "alphas": al,
            "U_p": U_p,
            "U_s0": U_s0,
            "M": len(gt),
            "B0": float(ch.get("B0", 0.0)),
            "Y0": ch.get("Y0", 0.0),
            "S": ch.get("S", None),
            "delta_total": d_tot,
            "rho": rho_ch,
        })
        total_s0 += len(gt)

    # Decision variables: [p[0..K], b0[0..C-1], s0_all[0..total_s0-1]]
    n_p = K + 1
    n_b = n_ch
    n_vars = n_p + n_b + total_s0

    A_ub_rows = []
    b_ub_vals = []
    A_eq_rows = []
    b_eq_vals = []

    # Slew-rate constraints |p[n] - p[n-1]| <= V_max * dt
    step_lim = float(V_max) * float(dt)
    for n in range(1, K + 1):
        r1 = np.zeros(n_vars, dtype=np.float64)
        r1[n] = 1.0
        r1[n - 1] = -1.0
        A_ub_rows.append(r1)
        b_ub_vals.append(step_lim)

        r2 = np.zeros(n_vars, dtype=np.float64)
        r2[n - 1] = 1.0
        r2[n] = -1.0
        A_ub_rows.append(r2)
        b_ub_vals.append(step_lim)

    # Observation constraints for n = k_start .. K
    # E01 & E04 exact sign-safe preimage encoding for y = min(g*u, S) + e, |e| <= rad, g in [1-rho, 1+rho]:
    #   For any threshold a, min_{g in [scale_lo, scale_hi]} (a / g) = a / scale_hi if a >= 0 else a / scale_lo
    #   For any threshold b, max_{g in [scale_lo, scale_hi]} (b / g) = b / scale_lo if b >= 0 else b / scale_hi
    def _u_min_preimage(a: float, s_lo: float, s_hi: float) -> float:
        return (a / s_hi) if a >= 0.0 else (a / s_lo)

    def _u_max_preimage(b: float, s_lo: float, s_hi: float) -> float:
        return (b / s_lo) if b >= 0.0 else (b / s_hi)

    saturated_mask = np.zeros((n_ch, obs_len), dtype=bool)
    s0_offset = n_p + n_b
    physically_infeasible = False
    for ci, op in enumerate(ch_ops):
        M_i = op["M"]
        S_i = op["S"]
        d_tot = op["delta_total"]
        scale_lo = (1.0 - op["rho"]) if use_multiplicative_rho else 1.0
        scale_hi = (1.0 + op["rho"]) if use_multiplicative_rho else 1.0
        if scale_lo <= 0.0:
            raise ValueError(f"rho must be < 1.0 for multiplicative mode, got {op['rho']}")
        for oi, n in enumerate(range(k_start, K + 1)):
            y_val = float(Y[ci, oi])
            rad = float(d_tot[n])
            row_base = np.zeros(n_vars, dtype=np.float64)
            row_base[:n_p] = op["U_p"][n, :]
            row_base[n_p + ci] = 1.0
            if M_i > 0:
                row_base[s0_offset : s0_offset + M_i] = op["U_s0"][n, :]

            # E01: Exact three-region hard-saturation active-set preimage
            if S_i is not None:
                S_val = float(S_i)
                if y_val - rad > S_val + 1e-12:
                    # Region 1: y - rad > S => impossible under y = min(g*u, S) + e, |e| <= rad
                    physically_infeasible = True
                    break
                elif y_val + rad < S_val - 1e-12:
                    # Region 2: strictly unsaturated y + rad < S => exact two-sided preimage
                    u_lo = _u_min_preimage(y_val - rad, scale_lo, scale_hi)
                    u_hi = _u_max_preimage(y_val + rad, scale_lo, scale_hi)
                    if rad == 0.0 and not use_multiplicative_rho:
                        A_eq_rows.append(row_base)
                        b_eq_vals.append(y_val)
                    else:
                        A_ub_rows.append(row_base)
                        b_ub_vals.append(u_hi)
                        A_ub_rows.append(-row_base)
                        b_ub_vals.append(-u_lo)
                else:
                    # Region 3: ambiguous saturation zone y in [S - rad, S + rad]
                    # Exact union of unsaturated [y - rad, S] and saturated [S, +inf) is g*u >= y - rad
                    saturated_mask[ci, oi] = True
                    u_lo = _u_min_preimage(y_val - rad, scale_lo, scale_hi)
                    A_ub_rows.append(-row_base)
                    b_ub_vals.append(-u_lo)
            else:
                if rad == 0.0 and not use_multiplicative_rho:
                    A_eq_rows.append(row_base)
                    b_eq_vals.append(y_val)
                else:
                    # E04: sign-safe exact two-sided preimage for any u in R
                    u_lo = _u_min_preimage(y_val - rad, scale_lo, scale_hi)
                    u_hi = _u_max_preimage(y_val + rad, scale_lo, scale_hi)
                    A_ub_rows.append(row_base)
                    b_ub_vals.append(u_hi)
                    A_ub_rows.append(-row_base)
                    b_ub_vals.append(-u_lo)
        if physically_infeasible:
            break
        s0_offset += M_i

    if physically_infeasible:
        steps = list(range(k_start, K + 1)) if eval_steps is None else [int(s) for s in eval_steps]
        return {
            "feasible": False,
            "abstained": True,
            "abstain_frames": np.ones(K + 1, dtype=bool),
            "p_lb": np.full(K + 1, np.nan, dtype=np.float64),
            "p_ub": np.full(K + 1, np.nan, dtype=np.float64),
            "p_mid": np.full(K + 1, np.nan, dtype=np.float64),
            "diameters": np.full(K + 1, np.nan, dtype=np.float64),
            "saturated_mask": saturated_mask,
            "eval_steps": steps,
            "n_lp_solved": 0,
        }

    A_ub = np.vstack(A_ub_rows) if A_ub_rows else None
    b_ub = np.asarray(b_ub_vals, dtype=np.float64) if b_ub_vals else None
    A_eq = np.vstack(A_eq_rows) if A_eq_rows else None
    b_eq = np.asarray(b_eq_vals, dtype=np.float64) if b_eq_vals else None

    bounds: List[Tuple[Optional[float], Optional[float]]] = []
    for n in range(n_p):
        if n == 0 and p0_fixed is not None:
            bounds.append((float(p0_fixed), float(p0_fixed)))
        else:
            bounds.append((float(p_min), float(H)))
    for op in ch_ops:
        B0 = op["B0"]
        bounds.append((-B0, B0))
    for op in ch_ops:
        Y0 = op["Y0"]
        for m in range(op["M"]):
            if Y0 is None:
                bounds.append((None, None))
            elif isinstance(Y0, (list, tuple, np.ndarray)):
                ym = Y0[m]
                bounds.append((None, None) if ym is None else (-float(ym), float(ym)))
            else:
                bounds.append((-float(Y0), float(Y0)))

    steps = list(range(k_start, K + 1)) if eval_steps is None else [int(s) for s in eval_steps]
    p_lb = np.full(K + 1, np.nan, dtype=np.float64)
    p_ub = np.full(K + 1, np.nan, dtype=np.float64)
    abstain_frames = np.zeros(K + 1, dtype=bool)
    fs_val = float(full_scale) if full_scale is not None else float(H - p_min)

    feasible = True
    n_lp = 0
    for n in steps:
        c_min = np.zeros(n_vars, dtype=np.float64)
        c_min[n] = 1.0
        r_min = _solve_lp_highs(c=c_min, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
        n_lp += 1
        if not r_min.success:
            feasible = False
            break
        p_lb[n] = float(r_min.fun)

        c_max = np.zeros(n_vars, dtype=np.float64)
        c_max[n] = -1.0
        r_max = _solve_lp_highs(c=c_max, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
        n_lp += 1
        if not r_max.success:
            feasible = False
            break
        p_ub[n] = float(-r_max.fun)

        if theta_abstain is not None and fs_val > 0.0:
            if (p_ub[n] - p_lb[n]) / fs_val > float(theta_abstain):
                abstain_frames[n] = True

    diameters = p_ub - p_lb
    p_mid = 0.5 * (p_lb + p_ub)
    return {
        "feasible": feasible,
        "abstained": (not feasible),
        "abstain_frames": abstain_frames,
        "p_lb": p_lb,
        "p_ub": p_ub,
        "p_mid": p_mid,
        "diameters": diameters,
        "saturated_mask": saturated_mask,
        "eval_steps": steps,
        "n_lp_solved": n_lp,
    }


# =============================================================================
# V2.0 WP3 & WP4 Extensions: Unified Exact PWL Boltzmann Identification,
# Strict Online Causal Sliding-Window Inversion, and Monotone Hammerstein PWL
# =============================================================================


def _pwl_boltzmann_mode_vec(p: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """
    O(N) exact piecewise-linear Boltzmann mode basis (unit G_tilde = 1):
        s[0] = 0,   s[n] = alpha * s[n-1] + (p[n] - p[n-1]),   alpha = exp(-dt / tau).
    Algebraically equivalent to the lower-triangular Toeplitz expansion:
        s[n] = p[n] - (1 - alpha) * sum_{j=0}^{n-1} alpha^{n-1-j} p[j] - alpha^n p[0].
    """
    p_arr = np.asarray(p, dtype=np.float64).reshape(-1)
    alpha = float(np.exp(-dt / float(tau)))
    out = np.zeros(len(p_arr), dtype=np.float64)
    s = 0.0
    for n in range(1, len(p_arr)):
        s = alpha * s + (p_arr[n] - p_arr[n - 1])
        out[n] = s
    return out


def fit_pwl_prony_channel_lp(
    p_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    dt: float,
    taus: Sequence[float],
    l1_reg: float = 1e-4,
    include_bias: bool = True,
    max_rows_per_traj: Optional[int] = 400,
) -> Dict[str, object]:
    """
    Identify signed exact piecewise-linear Boltzmann Prony parameters
    (G_inf, G_tilde_pos >= 0, G_tilde_neg >= 0, bias) minimizing minimax residual
    r + l1_reg * sum(G_tilde_pos + G_tilde_neg) strictly on supplied train trajectories:
        u[n] = G_inf * p[n] + sum_m (G_tilde_pos[m] - G_tilde_neg[m]) * s_m[n] + bias
        s_m[n] = alpha_m * s_m[n-1] + (p[n] - p[n-1]),   s_m[0] = 0.
    """
    m_modes = len(taus)
    alphas = np.array([float(np.exp(-dt / float(t))) for t in taus], dtype=np.float64)

    def build_phi(p_arr: np.ndarray) -> np.ndarray:
        pv = np.asarray(p_arr, dtype=np.float64).reshape(-1)
        cols = [pv[:, None]]
        pos_c, neg_c = [], []
        for tau in taus:
            sv = _pwl_boltzmann_mode_vec(pv, dt, float(tau))
            pos_c.append(sv[:, None])
            neg_c.append((-sv)[:, None])
        if m_modes > 0:
            cols.extend(pos_c)
            cols.extend(neg_c)
        if include_bias:
            cols.append(np.ones((len(pv), 1), dtype=np.float64))
        return np.hstack(cols)

    Phi_blocks, y_blocks = [], []
    for p_arr, y_arr in zip(p_list, y_list):
        Phi_i = build_phi(p_arr)
        y_i = np.asarray(y_arr, dtype=np.float64).reshape(-1)
        if max_rows_per_traj is not None and len(y_i) > max_rows_per_traj:
            idx = np.linspace(0, len(y_i) - 1, max_rows_per_traj, dtype=int)
            Phi_i = Phi_i[idx]
            y_i = y_i[idx]
        Phi_blocks.append(Phi_i)
        y_blocks.append(y_i)

    Phi = np.vstack(Phi_blocks)
    y = np.concatenate(y_blocks)
    n_tot, n_theta = Phi.shape

    c = np.zeros(n_theta + 1, dtype=np.float64)
    c[-1] = 1.0
    if m_modes > 0 and l1_reg > 0.0:
        c[1 : 1 + 2 * m_modes] = float(l1_reg)

    Phi_sp = sparse.csc_matrix(Phi)
    minus_one = sparse.csc_matrix(-np.ones((n_tot, 1), dtype=np.float64))
    A_ub = sparse.bmat([[Phi_sp, minus_one], [-Phi_sp, minus_one]], format="csc")
    b_ub = np.concatenate([y, -y])

    bounds: List[Tuple[Optional[float], Optional[float]]] = [(None, None)]
    bounds.extend([(0.0, None)] * (2 * m_modes))
    if include_bias:
        bounds.append((None, None))
    bounds.append((0.0, None))

    res = _solve_lp_highs(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds)
    if not res.success:
        raise RuntimeError(f"fit_pwl_prony_channel_lp failed: {res.message}")

    theta = res.x[:n_theta]
    G_inf = float(theta[0])
    G_tilde = theta[1 : 1 + m_modes] - theta[1 + m_modes : 1 + 2 * m_modes]
    G_tilde_pos = np.maximum(G_tilde, 0.0)
    G_tilde_neg = np.maximum(-G_tilde, 0.0)
    bias = float(theta[-1]) if include_bias else 0.0

    # Full-sequence infinity residual on train
    max_res = 0.0
    theta_canon = np.concatenate([[G_inf], G_tilde_pos, G_tilde_neg, [bias] if include_bias else []])
    for p_arr, y_arr in zip(p_list, y_list):
        pred = build_phi(p_arr) @ theta_canon
        max_res = max(max_res, float(np.max(np.abs(pred - np.asarray(y_arr, dtype=np.float64).reshape(-1)))))

    return {
        "G_inf": G_inf,
        "G_tilde": G_tilde,
        "G_tilde_pos": G_tilde_pos,
        "G_tilde_neg": G_tilde_neg,
        "alphas": alphas,
        "bias": bias,
        "r_inf_fit": max_res,
        "g_static": G_inf,
        "g_inst": G_inf + float(np.sum(G_tilde)),
    }


def fit_monotone_hammerstein_pwl(
    p_list: Sequence[np.ndarray],
    y_list: Sequence[np.ndarray],
    n_segments: int = 5,
    min_slope: float = 1e-3,
) -> Dict[str, object]:
    """
    WP4: Fit a strictly monotone piecewise-linear inverse static map y_tilde = psi^{-1}(y)
    with `n_segments` quantile intervals STRICTLY on train trajectories (zero leakage).
    Linearizes static sensor compression/saturation while preserving bijective monotonicity.
    """
    p_all = np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1) for p in p_list])
    y_all = np.concatenate([np.asarray(y, dtype=np.float64).reshape(-1) for y in y_list])
    sign = 1.0 if float(np.corrcoef(p_all, y_all)[0, 1]) >= 0.0 else -1.0

    knots = np.quantile(y_all, np.linspace(0.0, 1.0, n_segments + 1))
    # Deduplicate/pad strictly increasing knots
    for i in range(1, len(knots)):
        if knots[i] <= knots[i - 1] + 1e-12:
            knots[i] = knots[i - 1] + 1e-6

    M = len(knots) - 1
    # Subsample if very large for fast LP fit
    if len(y_all) > 2000:
        idx = np.linspace(0, len(y_all) - 1, 2000, dtype=int)
        y_fit, p_fit = y_all[idx], p_all[idx]
    else:
        y_fit, p_fit = y_all, p_all

    # Build hat-function basis B (N x (M+1)) such that psi^{-1}(y) = B @ v
    N = len(y_fit)
    B = np.zeros((N, M + 1), dtype=np.float64)
    for i, yv in enumerate(y_fit):
        if yv <= knots[0]:
            t = (yv - knots[0]) / (knots[1] - knots[0])
            B[i, 0] = 1.0 - t
            B[i, 1] = t
        elif yv >= knots[M]:
            t = (yv - knots[M - 1]) / (knots[M] - knots[M - 1])
            B[i, M - 1] = 1.0 - t
            B[i, M] = t
        else:
            j = int(np.searchsorted(knots, yv, side="right")) - 1
            j = max(0, min(M - 1, j))
            t = (yv - knots[j]) / (knots[j + 1] - knots[j])
            B[i, j] = 1.0 - t
            B[i, j + 1] = t

    # Monotone L2 least-squares PWL regression (preserves full dynamic range without L-inf shrinkage!)
    # Parameterize v[0] free and increments d[j] = sign * (v[j] - v[j-1]) >= min_slope * (knots[j] - knots[j-1])
    from scipy.optimize import lsq_linear

    # Build linear map T such that v = T @ u where u = [v0, d1, ..., dM]
    T = np.zeros((M + 1, M + 1), dtype=np.float64)
    T[:, 0] = 1.0
    for j in range(1, M + 1):
        T[j:, j] = sign
    BT = B @ T

    lb = np.array([-np.inf] + [float(min_slope) * float(knots[j] - knots[j - 1]) for j in range(1, M + 1)])
    ub = np.full(M + 1, np.inf, dtype=np.float64)
    lsq_res = lsq_linear(BT, p_fit, bounds=(lb, ub))
    if not lsq_res.success:
        raise RuntimeError(f"fit_monotone_hammerstein_pwl lsq_linear failed: {lsq_res.message}")

    v = T @ lsq_res.x
    slopes = np.diff(v) / np.diff(knots)
    abs_slopes = np.abs(slopes)
    slope_min = float(np.min(abs_slopes))
    slope_max = float(np.max(abs_slopes))
    rho_ham = float((slope_max - slope_min) / (slope_max + slope_min)) if (slope_max + slope_min) > 0 else 0.0
    r_inf_static = float(np.max(np.abs(B @ v - p_fit)))

    return {
        "knots": knots.tolist(),
        "values": v.tolist(),
        "slopes": slopes.tolist(),
        "sign": sign,
        "n_segments": M,
        "slope_min": slope_min,
        "slope_max": slope_max,
        "rho_ham": rho_ham,
        "train_static_r_inf": r_inf_static,
    }


def apply_monotone_hammerstein_pwl(y: np.ndarray, ham_model: Dict[str, object]) -> np.ndarray:
    """Apply fitted monotone PWL inverse static map y_tilde = psi^{-1}(y) with linear extrapolation."""
    y_arr = np.asarray(y, dtype=np.float64)
    knots = np.asarray(ham_model["knots"], dtype=np.float64)
    vals = np.asarray(ham_model["values"], dtype=np.float64)
    slopes = np.asarray(ham_model["slopes"], dtype=np.float64)
    out = np.interp(y_arr, knots, vals)
    lo_mask = y_arr < knots[0]
    hi_mask = y_arr > knots[-1]
    if np.any(lo_mask):
        out[lo_mask] = vals[0] + slopes[0] * (y_arr[lo_mask] - knots[0])
    if np.any(hi_mask):
        out[hi_mask] = vals[-1] + slopes[-1] * (y_arr[hi_mask] - knots[-1])
    return out


def solve_online_causal_pwl_enclosure(
    y_meas: np.ndarray,
    dt: float,
    channels: Sequence[Dict[str, object]],
    delta_per_channel: Sequence[float],
    p_bounds: Tuple[float, float],
    v_max: float,
    y0_per_channel: Sequence[Sequence[float]],
    causal_window: int = 30,
    eval_indices: Optional[Sequence[int]] = None,
    rho_per_channel: Optional[Sequence[float]] = None,
    eta_trans_per_channel: Optional[Sequence[float]] = None,
    theta_abstain: float = 0.85,
    full_scale: Optional[float] = None,
    frame_subspace_abstain: Optional[Sequence[bool]] = None,
) -> Dict[str, object]:
    """
    WP3-A: Strictly Online Causal Sliding-Window Certified Set Inversion using the
    UNIFIED Exact Piecewise-Linear Boltzmann Integration Kernel:
        s_{c,m}[n] = alpha_{c,m} * s_{c,m}[n-1] + G_tilde_{c,m} * (p[n] - p[n-1])
        u_c[n]     = G_inf_c * p[n] + sum_m s_{c,m}[n] + bias_c

    Strict Online Causality Guarantees:
    - ZERO global trajectory-level pre-peeking!
    - At each frame k, uses ONLY causal window [max(0, k - W + 1), k].
    - Retains rate bounds |p[n] - p[n-1]| <= v_max * dt, bounded unknown window-entry
      internal memory s_{c,m}[s] in [-Y0_{c,m}, Y0_{c,m}], and augmented calibration
      envelope Delta_cal(rho, n) (including rho*(Y0*alpha^n + B0)).
    - Checks online per-frame spatial subspace guard (if provided), causal window
      polytope feasibility, and width threshold (p_ub - p_lb)/FS > theta_abstain.
    """
    Y = np.asarray(y_meas, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch, n_steps = Y.shape
    deltas = np.asarray(delta_per_channel, dtype=np.float64)
    rhos = np.zeros(n_ch, dtype=np.float64) if rho_per_channel is None else np.asarray(rho_per_channel, dtype=np.float64)
    etas = np.zeros(n_ch, dtype=np.float64) if eta_trans_per_channel is None else np.asarray(eta_trans_per_channel, dtype=np.float64)
    # Strictly causal per-step |Delta y[n]| for Validation-Calibrated Empirical Transient Margin (E05: not a deterministic T5.2 ROM bound)
    dy_abs = np.zeros_like(Y)
    if n_steps > 1:
        dy_abs[:, 1:] = np.abs(np.diff(Y, axis=1))
    p_lo_dom, p_hi_dom = float(p_bounds[0]), float(p_bounds[1])
    fs_val = float(full_scale) if full_scale is not None else (p_hi_dom - p_lo_dom)
    step_lim = float(v_max) * float(dt)

    indices = list(range(n_steps)) if eval_indices is None else [int(i) for i in eval_indices]
    p_lb = np.full(n_steps, np.nan, dtype=np.float64)
    p_ub = np.full(n_steps, np.nan, dtype=np.float64)
    p_mid = np.full(n_steps, np.nan, dtype=np.float64)
    abstain_code = np.zeros(n_steps, dtype=np.int8)  # 0=valid, 1=subspace, 2=polytope_infeas, 3=width
    n_lp_solved = 0

    # Cache window operators by window length wlen
    cache = {}
    W_max = int(causal_window)

    for k in indices:
        # 1. Online causal per-frame spatial subspace guard (strictly current frame k only)
        if frame_subspace_abstain is not None and bool(frame_subspace_abstain[k]):
            abstain_code[k] = 1
            continue

        s = max(0, k - W_max + 1)
        wlen = k - s + 1
        K_w = wlen - 1

        if wlen not in cache:
            tot_m = sum(len(ch["G_tilde"]) for ch in channels)
            n_vars = wlen + tot_m
            obs_rows = []
            bias_vec = []
            rad_vec = []
            m_off = wlen
            for ci, ch in enumerate(channels):
                gt = np.asarray(ch["G_tilde"], dtype=np.float64)
                al = np.asarray(ch["alphas"], dtype=np.float64)
                M_i = len(gt)
                U_p, U_s0 = build_exact_pwl_operator(K_w, float(ch["G_inf"]), gt, al)
                d_cal_w = compute_calibration_envelope(
                    float(rhos[ci]), float(ch["G_inf"]), gt, al,
                    H=max(abs(p_lo_dom), abs(p_hi_dom)), V_max=v_max, dt=dt, n_steps=K_w,
                    Y0=y0_per_channel[ci], B0=0.0,
                )
                row_block = np.zeros((wlen, n_vars), dtype=np.float64)
                row_block[:, :wlen] = U_p
                if M_i > 0:
                    row_block[:, m_off : m_off + M_i] = U_s0
                obs_rows.append(row_block)
                bias_vec.append(np.full(wlen, float(ch.get("bias", 0.0)), dtype=np.float64))
                rad_vec.append(float(deltas[ci]) + d_cal_w)
                m_off += M_i

            C_obs = np.vstack(obs_rows)
            b_stack = np.concatenate(bias_vec)
            rad_stack = np.concatenate(rad_vec)

            # Rate constraints |p[n] - p[n-1]| <= step_lim
            rate_rows = []
            rate_rhs = []
            for j in range(1, wlen):
                r1 = np.zeros(n_vars, dtype=np.float64); r1[j] = 1.0; r1[j - 1] = -1.0
                r2 = np.zeros(n_vars, dtype=np.float64); r2[j - 1] = 1.0; r2[j] = -1.0
                rate_rows.extend([r1, r2])
                rate_rhs.extend([step_lim, step_lim])

            A_ub_base = sparse.csc_matrix(
                np.vstack([C_obs, -C_obs] + ([np.vstack(rate_rows)] if rate_rows else []))
            )
            rate_rhs_arr = np.asarray(rate_rhs, dtype=np.float64)

            bounds_w: List[Tuple[float, float]] = [(p_lo_dom, p_hi_dom)] * wlen
            for ci in range(n_ch):
                for ym in y0_per_channel[ci]:
                    bounds_w.append((-abs(float(ym)), abs(float(ym))))

            cache[wlen] = (A_ub_base, b_stack, rad_stack, rate_rhs_arr, bounds_w, n_vars)

        A_ub_w, b_stack, rad_stack, rate_rhs_arr, bounds_w, n_vars = cache[wlen]
        y_win = Y[:, s : k + 1].reshape(-1) - b_stack
        trans_margin = (etas[:, None] * dy_abs[:, s : k + 1]).reshape(-1)
        tot_rad = rad_stack + trans_margin
        b_ub_w = np.concatenate([y_win + tot_rad, -y_win + tot_rad, rate_rhs_arr])

        target_idx = wlen - 1
        c_min = np.zeros(n_vars, dtype=np.float64); c_min[target_idx] = 1.0
        r_min = _solve_lp_highs(c=c_min, A_ub=A_ub_w, b_ub=b_ub_w, bounds=bounds_w)
        n_lp_solved += 1
        if not r_min.success:
            # Causal window infeasible or numerical failure -> safe online ABSTAIN
            abstain_code[k] = 2
            continue

        c_max = np.zeros(n_vars, dtype=np.float64); c_max[target_idx] = -1.0
        r_max = _solve_lp_highs(c=c_max, A_ub=A_ub_w, b_ub=b_ub_w, bounds=bounds_w)
        n_lp_solved += 1
        if not r_max.success:
            abstain_code[k] = 2
            continue

        lb_k = float(r_min.fun)
        ub_k = float(-r_max.fun)
        p_lb[k] = lb_k
        p_ub[k] = ub_k
        p_mid[k] = 0.5 * (lb_k + ub_k)
        if fs_val > 0.0 and ((ub_k - lb_k) / fs_val) > float(theta_abstain):
            abstain_code[k] = 3

    return {
        "p_lb": p_lb,
        "p_ub": p_ub,
        "p_mid": p_mid,
        "abstain_code": abstain_code,
        "eval_indices": indices,
        "n_lp_solved": n_lp_solved,
        "causal_window": W_max,
    }


