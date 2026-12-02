"""
P62 Stage 1 — Traditional White-Box Direct Prony Inverse Filter Baseline.

Physical / Signal-Processing Model:
Given nominal causal Prony forward operator identified strictly on train/val:
    z_m[k] = alpha_m * z_m[k-1] + (1 - alpha_m) * p[k],    alpha_m = exp(-dt / tau_m)
    y_c[k] = g0_c * p[k] + sum_m w_{c,m} * z_m[k] + b_c,   w_{c,m} = g_pos_{c,m} - g_neg_{c,m}

Substituting z_m[k] into y_c[k] yields the exact instantaneous algebraic relation:
    y_c[k] - b_c - sum_m w_{c,m} * alpha_m * z_m[k-1] = g_inst_c * p[k]
where g_inst_c = g0_c + sum_m w_{c,m} * (1 - alpha_m).

The classical white-box Direct Prony Inverse Filter causally inverts this relation at every step k
(via exact least-squares across C channels when C > 1), under the standard passive-sensor naive
initial-condition assumption z_m[-1] = 0 (no unknown preload estimation, no noise-robust LP envelope,
no ABSTAIN detection):
    p_inv[k] = dot(g_inst, y[:, k] - b - W_prev @ z_prev) / ||g_inst||_2^2
    z_m[k]   = alpha_m * z_m[k-1] + (1 - alpha_m) * p_inv[k]

To expose divergence/instability honestly without masking physical failure, if |p_inv[k]| exceeds
a numeric overflow safeguard (1e6), the filter records `diverged=True` and preserves the raw value
up to float64 overflow.
"""

import math
from typing import Dict, List, Sequence
import numpy as np


def direct_prony_inverse_filter(
    y_meas: np.ndarray,
    dt: float,
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
    z_init: Sequence[float] = None,
) -> Dict[str, object]:
    """
    Causal direct algebraic inverse filtering of a multi-channel (or scalar) Prony model.
    By default assumes z_init = 0 (classical passive-sensor baseline without unknown preload estimation).
    """
    Y = np.asarray(y_meas, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch, n_steps = Y.shape
    m_modes = len(taus)
    assert n_ch == len(channels)

    alphas = np.array([math.exp(-dt / float(tau)) for tau in taus], dtype=np.float64)
    oma = 1.0 - alphas

    g_inst = np.zeros(n_ch, dtype=np.float64)
    W_prev = np.zeros((n_ch, m_modes), dtype=np.float64)
    bias = np.zeros(n_ch, dtype=np.float64)

    for c_idx, ch in enumerate(channels):
        g0 = float(ch["g0"])
        w = np.asarray(ch["g_pos"], dtype=np.float64) - np.asarray(ch["g_neg"], dtype=np.float64)
        g_inst[c_idx] = g0 + float(np.dot(w, oma))
        W_prev[c_idx, :] = w * alphas
        bias[c_idx] = float(ch.get("bias", 0.0))

    denom = float(np.dot(g_inst, g_inst))
    if denom < 1e-18:
        raise ValueError("Direct Prony inverse filter singular: ||g_inst||_2^2 == 0")

    # Compute exact discrete inverse filter poles (eigenvalues of feedback matrix F)
    # z[k] = (diag(alpha) - outer(oma, (g_inst^T W_prev)/denom)) z[k-1] + ...
    if m_modes > 0:
        fb_row = (g_inst @ W_prev) / denom  # shape (M,)
        F_mat = np.diag(alphas) - np.outer(oma, fb_row)
        eigs = np.linalg.eigvals(F_mat)
        spectral_radius = float(np.max(np.abs(eigs)))
    else:
        spectral_radius = 0.0

    z = np.zeros(m_modes, dtype=np.float64) if z_init is None else np.asarray(z_init, dtype=np.float64).copy()
    p_inv = np.zeros(n_steps, dtype=np.float64)
    diverged = False

    for k in range(n_steps):
        resid_k = Y[:, k] - bias - (W_prev @ z if m_modes > 0 else 0.0)
        pk = float(np.dot(g_inst, resid_k) / denom)
        if not np.isfinite(pk) or abs(pk) > 1e6:
            diverged = True
            pk = float(np.clip(pk, -1e6, 1e6)) if np.isfinite(pk) else 1e6
        p_inv[k] = pk
        if m_modes > 0:
            z = alphas * z + oma * pk

    return {
        "p_hat": p_inv,
        "z0_assumed": (np.zeros(m_modes) if z_init is None else np.asarray(z_init, dtype=np.float64)).tolist(),
        "spectral_radius": spectral_radius,
        "diverged": diverged,
        "abstained": False,  # Classical direct inverse filter never abstains
    }
