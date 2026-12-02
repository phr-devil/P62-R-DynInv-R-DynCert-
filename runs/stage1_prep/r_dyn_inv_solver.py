"""
R-DynInv Solver (P62 Stage 1) — Robust Dynamic Inversion via HiGHS Linear Programming
with Signed (Positive / Negative) Prony Viscoelastic Modal Decomposition.

Physical Isolation Notice:
- This module performs LP assembly, Prony modal identification, minimax point inversion,
  and certified worst-case outer-enclosure computation.
- Independent verification MUST be performed exclusively via `src/verify_dyn_inv.py`
  (or `src/verify_fem_enclosure.py`), which shares no forward-operator code with this module.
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


def _solve_lp_highs(c, A_ub, b_ub, bounds):
    res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs-ds", options=HIGHS_OPTIONS)
    if not res.success:
        res = linprog(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options=HIGHS_OPTIONS)
    return res


def build_prony_mode_matrix(n_steps: int, dt: float, tau: float) -> np.ndarray:
    """
    Build causal N x N lower-triangular discrete Prony filter matrix H_m for time constant tau > 0:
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

    Expected dimensions:
        N x (1 + 2*M + (1 if include_bias else 0))
    """
    p_vec = np.asarray(p, dtype=np.float64).reshape(-1)
    n_steps = len(p_vec)
    m_modes = len(taus)

    pos_cols = []
    neg_cols = []
    for tau in taus:
        H_m = build_prony_mode_matrix(n_steps, dt, float(tau))
        resp = H_m @ p_vec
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
    assert Phi.shape == (n_steps, expected_cols), (
        f"LP design matrix shape mismatch: got {Phi.shape}, expected {(n_steps, expected_cols)}"
    )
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
        Phi_i, meta_i = build_signed_prony_design_matrix(p_arr, dt, taus, include_bias=include_bias)
        Phi_blocks.append(Phi_i)
        y_blocks.append(np.asarray(y_arr, dtype=np.float64).reshape(-1))

    Phi = np.vstack(Phi_blocks)
    y = np.concatenate(y_blocks)
    n_tot, n_theta = Phi.shape

    # Variables: [theta (n_theta), r (1)]
    # Constraints:
    #   Phi @ theta - r <= y
    #  -Phi @ theta - r <= -y
    c = np.zeros(n_theta + 1, dtype=np.float64)
    c[-1] = 1.0
    if m_modes > 0 and l1_reg > 0.0:
        c[1 : 1 + 2 * m_modes] = l1_reg

    Phi_sp = sparse.csc_matrix(Phi)
    minus_one = sparse.csc_matrix(-np.ones((n_tot, 1), dtype=np.float64))
    A_ub = sparse.bmat([[Phi_sp, minus_one], [-Phi_sp, minus_one]], format="csc")
    b_ub = np.concatenate([y, -y])

    bounds: List[Tuple[Optional[float], Optional[float]]] = [(None, None)]  # g0 free
    for _ in range(2 * m_modes):
        bounds.append((0.0, None))  # g_pos >= 0, g_neg >= 0
    if include_bias:
        bounds.append((None, None))  # bias free
    bounds.append((0.0, None))  # r >= 0

    res = _solve_lp_highs(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds)
    if not res.success:
        raise RuntimeError(f"fit_prony_channel_lp HiGHS failed: {res.message}")

    theta = res.x[:n_theta]
    r_inf = float(res.x[-1])
    g0 = float(theta[0])
    g_pos_raw = theta[1 : 1 + m_modes].copy()
    g_neg_raw = theta[1 + m_modes : 1 + 2 * m_modes].copy()
    # Canonical non-overlapping signed decomposition to prevent +H_m / -H_m cancellation
    g_signed = g_pos_raw - g_neg_raw
    g_pos = np.maximum(g_signed, 0.0)
    g_neg = np.maximum(-g_signed, 0.0)
    bias = float(theta[-1]) if include_bias else 0.0

    return {
        "g0": g0,
        "g_pos": g_pos,
        "g_neg": g_neg,
        "g_signed": g_signed,
        "bias": bias,
        "r_inf_fit": r_inf,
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
    """
    Assemble exact causal forward operator A (N x N) and initial-hereditary-state
    decay operator B_init (N x M) for a single channel:
        y[k] = (A @ p)[k] + (B_init @ z0)[k] + bias
    where z0[m] = z_m[-1] is the initial Prony hereditary state prior to k=0.
    """
    m_modes = len(taus)
    g_pos_arr = np.asarray(g_pos, dtype=np.float64)
    g_neg_arr = np.asarray(g_neg, dtype=np.float64)
    assert len(g_pos_arr) == m_modes and len(g_neg_arr) == m_modes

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


def _assemble_multichannel_operators(
    n_steps: int,
    dt: float,
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
) -> Tuple[sparse.csc_matrix, sparse.csc_matrix, np.ndarray]:
    A_list = []
    B_list = []
    b_list = []
    for ch in channels:
        A_c, B_c = build_forward_operators(
            n_steps=n_steps,
            dt=dt,
            taus=taus,
            g0=float(ch["g0"]),
            g_pos=ch["g_pos"],
            g_neg=ch["g_neg"],
        )
        A_list.append(sparse.csc_matrix(A_c))
        B_list.append(sparse.csc_matrix(B_c))
        b_list.append(np.full(n_steps, float(ch.get("bias", 0.0)), dtype=np.float64))

    A_stack = sparse.vstack(A_list, format="csc")
    B_stack = sparse.vstack(B_list, format="csc")
    b_stack = np.concatenate(b_list)
    return A_stack, B_stack, b_stack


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
    Solve HiGHS Chebyshev minimax point inversion LP:
        min_{p, z0, r >= 0} r
        s.t. |w_c * (A_c p + B_c z0 + b_c - y_c)| <= r
    """
    Y = np.asarray(y_meas, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch, n_steps = Y.shape
    m_modes = len(taus)
    assert n_ch == len(channels)

    A_stack, B_stack, b_stack = _assemble_multichannel_operators(n_steps, dt, taus, channels)
    y_vec = Y.reshape(-1)
    rhs = y_vec - b_stack

    if channel_weights is None:
        w_vec = np.ones(n_ch * n_steps, dtype=np.float64)
    else:
        w_vec = np.repeat(np.asarray(channel_weights, dtype=np.float64), n_steps)

    W = sparse.diags(w_vec, format="csc")
    WA = W @ A_stack
    WB = W @ B_stack
    wrhs = w_vec * rhs
    n_obs = n_ch * n_steps

    # Variables: [p (N), z0 (M), r (1)]
    c = np.zeros(n_steps + m_modes + 1, dtype=np.float64)
    c[-1] = 1.0
    minus_one = sparse.csc_matrix(-np.ones((n_obs, 1), dtype=np.float64))

    A_ub = sparse.bmat(
        [
            [WA, WB, minus_one],
            [-WA, -WB, minus_one],
        ],
        format="csc",
    )
    b_ub = np.concatenate([wrhs, -wrhs])

    bounds: List[Tuple[Optional[float], Optional[float]]] = (
        [p_bounds] * n_steps + [z0_bounds] * m_modes + [(0.0, None)]
    )
    res = _solve_lp_highs(c=c, A_ub=A_ub, b_ub=b_ub, bounds=bounds)
    if not res.success:
        raise RuntimeError(f"solve_r_dyn_inv_point_lp HiGHS failed: {res.message}")

    p_hat = res.x[:n_steps].copy()
    z0_hat = res.x[n_steps : n_steps + m_modes].copy()
    r_star_lp = float(res.x[-1])
    # Exact primal residual of (p_hat, z0_hat) under the weighted LP operator
    r_eval = float(np.max(np.abs(WA @ p_hat + WB @ z0_hat - wrhs)))
    return {
        "p_hat": p_hat,
        "z0_hat": z0_hat,
        "r_star": r_eval,
        "r_star_lp": r_star_lp,
        "lp_primal_slack": abs(r_eval - r_star_lp),
        "A_shape": list(A_stack.shape),
        "B_init_shape": list(B_stack.shape),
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
) -> Dict[str, object]:
    """
    Compute certified outer enclosure [p_lb[k], p_ub[k]] via HiGHS LP under bounded
    channel residual envelope:
        -delta_c <= (A_c p + B_c z0 + b_c - y_c)[t] <= +delta_c,   for all c, t
        p_lb_dom <= p[t] <= p_ub_dom,   z0_lb <= z0[m] <= z0_ub.

    Also returns minimax point estimate p_hat and r_star.
    """
    Y = np.asarray(y_meas, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch, n_steps = Y.shape
    m_modes = len(taus)
    deltas = np.asarray(delta_per_channel, dtype=np.float64)
    assert n_ch == len(channels) == len(deltas)

    point_res = solve_r_dyn_inv_point_lp(
        y_meas=Y,
        dt=dt,
        taus=taus,
        channels=channels,
        p_bounds=p_bounds,
        z0_bounds=z0_bounds,
    )

    A_stack, B_stack, b_stack = _assemble_multichannel_operators(n_steps, dt, taus, channels)
    y_vec = Y.reshape(-1)
    rhs = y_vec - b_stack
    delta_vec = np.repeat(deltas, n_steps)

    # Feasible polytope:
    #   A p + B z0 <= rhs + delta
    #  -A p - B z0 <= -rhs + delta
    A_ub = sparse.bmat([[A_stack, B_stack], [-A_stack, -B_stack]], format="csc")
    b_ub = np.concatenate([rhs + delta_vec, -rhs + delta_vec])
    bounds = [p_bounds] * n_steps + [z0_bounds] * m_modes

    if eval_indices is None:
        indices = list(range(n_steps))
    else:
        indices = [int(i) for i in eval_indices]

    p_lb = np.full(n_steps, np.nan, dtype=np.float64)
    p_ub = np.full(n_steps, np.nan, dtype=np.float64)
    n_vars = n_steps + m_modes
    n_lp_solved = 0

    for k in indices:
        c_min = np.zeros(n_vars, dtype=np.float64)
        c_min[k] = 1.0
        r_min = _solve_lp_highs(c=c_min, A_ub=A_ub, b_ub=b_ub, bounds=bounds)
        if not r_min.success:
            raise RuntimeError(
                f"Enclosure LP infeasible at k={k} (min): {r_min.message}; "
                f"point r_star={point_res['r_star']:.6e}, min_delta={deltas.min():.6e}"
            )
        p_lb[k] = float(r_min.fun)

        c_max = np.zeros(n_vars, dtype=np.float64)
        c_max[k] = -1.0
        r_max = _solve_lp_highs(c=c_max, A_ub=A_ub, b_ub=b_ub, bounds=bounds)
        if not r_max.success:
            raise RuntimeError(f"Enclosure LP infeasible at k={k} (max): {r_max.message}")
        p_ub[k] = float(-r_max.fun)
        n_lp_solved += 2

    return {
        "p_hat": point_res["p_hat"],
        "z0_hat": point_res["z0_hat"],
        "r_star": point_res["r_star"],
        "r_star_lp": point_res["r_star_lp"],
        "lp_primal_slack": point_res["lp_primal_slack"],
        "p_lb": p_lb,
        "p_ub": p_ub,
        "eval_indices": indices,
        "n_lp_solved": n_lp_solved,
        "A_shape": point_res["A_shape"],
        "B_init_shape": point_res["B_init_shape"],
        "delta_per_channel": deltas.tolist(),
    }
