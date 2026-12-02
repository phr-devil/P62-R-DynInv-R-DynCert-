"""
ViscoCoDesign (P62 Phase II) — Material Relaxation Spectrum Co-Design & Resource Ladder Solver.

Implements:
1. Theorem T3.2 analytic baselines:
   - Critical readout noise threshold: delta_crit = 0.5 * G_eff_max * eps_req
   - Minimum heterogeneous channel count logarithmic ladder: N_min
2. Theorem 1.1 optimal log-uniform relaxation spectrum:
   - tau_k* = tau_min * (tau_max / tau_min)^((k - 1) / (K - 1))
3. Modulus-budget-constrained co-design optimizer:
   - Constraint: sum_i (G_{i,inf} + sum_k |G_{i,k}|) <= B_G
   - Allocates heterogeneous stiffness and signed (positive / reverse-creep negative)
     relaxation modes across channels, evaluating exact worst-case collision diameter
     via R-DynCert and quantifying the Minimax risk compression ratio relative to a
     homogeneous baseline array of equal modulus budget.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from r_dyn_cert import certify_linear_viscoelastic_collision


def compute_critical_noise_threshold(G_eff_max: float, eps_req: float) -> float:
    """Theorem T3.2 critical readout noise threshold: delta_crit = 0.5 * G_eff_max * eps_req."""
    if G_eff_max <= 0.0 or eps_req < 0.0:
        raise ValueError("G_eff_max must be positive and eps_req non-negative.")
    return 0.5 * float(G_eff_max) * float(eps_req)


def compute_log_uniform_spectrum(tau_min: float, tau_max: float, K: int) -> np.ndarray:
    """
    Theorem 1.1 optimal log-uniform relaxation spectrum:
        tau_k* = tau_min * (tau_max / tau_min)^((k - 1) / (K - 1)),  k = 1..K.
    """
    if tau_min <= 0.0 or tau_max < tau_min:
        raise ValueError(f"Require 0 < tau_min <= tau_max, got ({tau_min}, {tau_max})")
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    if K == 1:
        return np.array([float(tau_min)], dtype=np.float64)
    exponents = np.arange(K, dtype=np.float64) / float(K - 1)
    return float(tau_min) * ((float(tau_max) / float(tau_min)) ** exponents)


def compute_min_heterogeneous_channels(
    tau_min: float,
    tau_max: float,
    eps_req: float,
    delta: float,
    G_eff_max: float,
    r_max: float = 2.0,
) -> Dict[str, object]:
    """
    Theorem T3.2 logarithmic channel-count resource ladder N_min.
    Returns feasibility status (delta <= delta_crit) and required channel count N_min
    to span [tau_min, tau_max] with adjacent modal ratio <= r_max.
    """
    delta_crit = compute_critical_noise_threshold(G_eff_max, eps_req)
    feasible = float(delta) <= delta_crit + 1e-15
    if tau_max <= tau_min:
        n_min = 1
    else:
        n_min = int(math.ceil(math.log(float(tau_max) / float(tau_min)) / math.log(float(r_max)))) + 1
    return {
        "feasible": feasible,
        "delta": float(delta),
        "delta_crit": delta_crit,
        "margin_ratio": float(delta / delta_crit) if delta_crit > 0.0 else float("inf"),
        "N_min": n_min,
        "optimal_taus": compute_log_uniform_spectrum(tau_min, tau_max, n_min).tolist(),
    }


def compute_array_modulus_budget(channels: Sequence[Dict[str, object]]) -> float:
    """Compute total L1 modulus budget sum_i (|G_{i,inf}| + sum_k |G_{i,k}|)."""
    total = 0.0
    for ch in channels:
        total += abs(float(ch.get("G_inf", 0.0)))
        if "G_tilde" in ch:
            total += float(np.sum(np.abs(np.asarray(ch["G_tilde"], dtype=np.float64))))
        elif "G_k" in ch:
            total += float(np.sum(np.abs(np.asarray(ch["G_k"], dtype=np.float64))))
    return float(total)


def optimize_modulus_budget_codesign(
    B_G: float,
    n_channels: int,
    K: int,
    dt: float,
    delta: float,
    tau_min: float = 0.5,
    tau_max: float = 10.0,
    H: float = 10.0,
    V_max: float = 5.0,
    Y0: float = 0.0,
    allow_negative_creep: bool = True,
    n_grid: int = 9,
) -> Dict[str, object]:
    """
    Co-design heterogeneous stiffness and relaxation-time allocation under total modulus
    budget sum_i (G_{i,inf} + sum_k |G_{i,k}|) <= B_G.

    Compares:
    1. Homogeneous baseline: equal budget B_G / n_channels per channel with identical
       50/50 static-viscoelastic split at geometric-mean relaxation time.
    2. Heterogeneous / reverse-creep differential co-design: concentrates dominant static
       stiffness on a high-gain anchor channel while equipping companion channels with
       log-uniform (or reverse-creep negative-weight) relaxation modes.

    Returns exact worst-case collision diameters for both designs and the Minimax
    worst-case risk compression ratio (diam_homo / diam_hetero).
    """
    if B_G <= 0.0 or n_channels < 1:
        raise ValueError("B_G must be positive and n_channels >= 1.")

    taus_opt = compute_log_uniform_spectrum(tau_min, tau_max, max(1, n_channels))
    alpha_mid = float(math.exp(-dt / math.sqrt(tau_min * tau_max)))

    # 1. Homogeneous baseline array (equal budget split across channels)
    per_ch = float(B_G) / float(n_channels)
    homo_channels = [
        {"G_inf": 0.5 * per_ch, "G_tilde": [0.5 * per_ch], "alphas": [alpha_mid], "Y0": Y0}
        for _ in range(n_channels)
    ]
    homo_cert = certify_linear_viscoelastic_collision(
        K=K, dt=dt, channels=homo_channels, delta=delta, H=H, V_max=V_max, Y0=Y0,
    )
    homo_diam = float(homo_cert["worst_diameter"])

    # 2. Heterogeneous co-design search under exact budget sum_i (G_inf + sum|G_tilde|) <= B_G
    best_diam = homo_diam
    best_channels = homo_channels
    best_cfg_name = "homogeneous_baseline"

    if n_channels >= 2:
        alphas_opt = [float(math.exp(-dt / t)) for t in taus_opt]
        # Grid over anchor fraction f_anchor in [0.5, 0.9] and reverse-creep fraction
        for f_anchor in np.linspace(0.5, 0.9, n_grid):
            g_anchor = float(f_anchor * B_G)
            rem_per_ch = float((1.0 - f_anchor) * B_G) / float(n_channels - 1)
            for sign_mode in ([-1.0, 1.0] if allow_negative_creep else [1.0]):
                for frac_visco in (0.0, 0.25, 0.4):
                    g_inf_c = rem_per_ch * (1.0 - frac_visco)
                    g_vis_c = sign_mode * rem_per_ch * frac_visco
                    # Ensure instantaneous positive-definiteness on every channel
                    if g_inf_c + g_vis_c <= 1e-6:
                        continue
                    cand = [{"G_inf": g_anchor, "G_tilde": [], "alphas": [], "Y0": 0.0}]
                    for ci in range(1, n_channels):
                        cand.append({
                            "G_inf": g_inf_c,
                            "G_tilde": [g_vis_c] if abs(g_vis_c) > 0.0 else [],
                            "alphas": [alphas_opt[ci]] if abs(g_vis_c) > 0.0 else [],
                            "Y0": Y0 if abs(g_vis_c) > 0.0 else 0.0,
                        })
                    budget_used = compute_array_modulus_budget(cand)
                    if budget_used > B_G + 1e-12:
                        continue
                    cert = certify_linear_viscoelastic_collision(
                        K=K, dt=dt, channels=cand, delta=delta, H=H, V_max=V_max, Y0=Y0,
                    )
                    if cert["status"] != "UNRESOLVED" and float(cert["worst_diameter"]) < best_diam - 1e-12:
                        best_diam = float(cert["worst_diameter"])
                        best_channels = cand
                        best_cfg_name = (
                            f"hetero_anchor_{f_anchor:.2f}_visco_{frac_visco:.2f}_"
                            f"{'revcreep' if sign_mode < 0 else 'pos'}"
                        )

    compression_ratio = float(homo_diam / best_diam) if best_diam > 0.0 else float("inf")
    risk_reduction_pct = 100.0 * (1.0 - best_diam / homo_diam) if homo_diam > 0.0 else 0.0

    return {
        "B_G": float(B_G),
        "n_channels": n_channels,
        "optimal_taus": taus_opt.tolist(),
        "homo_worst_diameter": homo_diam,
        "hetero_worst_diameter": best_diam,
        "minimax_compression_ratio": compression_ratio,
        "worst_case_risk_reduction_pct": risk_reduction_pct,
        "best_config_name": best_cfg_name,
        "homo_channels": homo_channels,
        "best_channels": best_channels,
        "budget_used": compute_array_modulus_budget(best_channels),
    }
