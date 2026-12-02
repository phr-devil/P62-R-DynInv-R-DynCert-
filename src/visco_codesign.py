"""
ViscoCoDesign (P62 V2.0 — WP5 & WP6) — Continuous-Modulus Passive Material Relaxation
Spectrum Co-Design, Controlled Group A–F Ablation, and Bilevel Minimax Spectrum Optimizer.

V2.0 Physical Rigor Guarantees:
1. Continuous physical modulus budget ONLY:
       B_G = sum_i (|G_{i,inf}| + sum_k |G_{i,k}|) <= B_G_max
   (NEVER substituting discrete step stiffness G_tilde_k for continuous G_k).
2. Strict thermodynamic passivity:
       G_{i,inf} >= 0,  G_{i,k} >= 0  for all physical channels i, k.
   Reverse-creep response is physically realized via differential readout y_diff = y_1 - y_2
   of two passive positive channels, with explicit noise propagation (both sqrt(2)*delta
   uncorrelated RMS and 2*delta worst-case L_inf).
3. Controlled Group A–F ablation isolating budget concentration, timescale heterogeneity,
   and passive differential memory complementarity against the optimal homogeneous baseline.
4. Bilevel Minimax optimal relaxation spectrum solver (N=4 channels) comparing log-uniform
   vs bilevel-optimized spectra across transient, unknown-initial-state hold, and mixed tasks.
"""

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from r_dyn_cert import certify_linear_viscoelastic_collision
from r_dyn_inv_solver import compute_piecewise_linear_stiffness


def compute_critical_noise_threshold(G_eff_max: float, eps_req: float) -> float:
    """Theorem T3.2 critical readout noise threshold: delta_crit = 0.5 * G_eff_max * eps_req."""
    if G_eff_max <= 0.0 or eps_req < 0.0:
        raise ValueError("G_eff_max must be positive and eps_req non-negative.")
    return 0.5 * float(G_eff_max) * float(eps_req)


def compute_log_uniform_spectrum(tau_min: float, tau_max: float, K: int) -> np.ndarray:
    """Theorem 1.1 log-uniform relaxation spectrum tau_k* = tau_min * (tau_max/tau_min)^((k-1)/(K-1))."""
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
    """Theorem T3.2 logarithmic channel-count resource ladder N_min."""
    delta_crit = compute_critical_noise_threshold(G_eff_max, eps_req)
    feasible = float(delta) <= delta_crit + 1e-15
    n_min = 1 if tau_max <= tau_min else int(math.ceil(math.log(float(tau_max) / float(tau_min)) / math.log(float(r_max)))) + 1
    return {
        "feasible": feasible,
        "delta": float(delta),
        "delta_crit": delta_crit,
        "margin_ratio": float(delta / delta_crit) if delta_crit > 0.0 else float("inf"),
        "N_min": n_min,
        "optimal_taus": compute_log_uniform_spectrum(tau_min, tau_max, n_min).tolist(),
    }


def compute_array_modulus_budget(channels: Sequence[Dict[str, object]]) -> float:
    """
    Compute total continuous physical L1 modulus budget:
        B_G = sum_i (|G_{i,inf}| + sum_k |G_{i,k}|).
    Falls back to G_tilde only for legacy benchmark dicts that lack G_k.
    """
    total = 0.0
    for ch in channels:
        total += abs(float(ch.get("G_inf", 0.0)))
        if "G_k" in ch:
            total += float(np.sum(np.abs(np.asarray(ch["G_k"], dtype=np.float64))))
        elif "G_tilde" in ch:
            total += float(np.sum(np.abs(np.asarray(ch["G_tilde"], dtype=np.float64))))
    return float(total)


def _validate_passive_continuous_channels(channels: Sequence[Dict[str, object]], B_G_max: float) -> float:
    """Enforce G_inf >= 0, G_k >= 0 (thermodynamic passivity) and continuous budget <= B_G_max."""
    total = 0.0
    for ch in channels:
        g_inf = float(ch["G_inf"])
        gk = np.asarray(ch.get("G_k", []), dtype=np.float64)
        if g_inf < -1e-15 or np.any(gk < -1e-15):
            raise ValueError(f"Passivity violation: negative physical modulus in {ch}")
        total += g_inf + float(np.sum(gk))
    if total > B_G_max + 1e-12:
        raise ValueError(f"Continuous modulus budget exceeded: {total:.6f} > {B_G_max:.6f}")
    return total


def _eval_passive_array_diameter(
    phys_channels: Sequence[Dict[str, object]],
    K: int,
    dt: float,
    delta: float,
    H: float = 10.0,
    V_max: float = 5.0,
    Y0_frac: float = 0.25,
    target_steps: Optional[Sequence[int]] = None,
    hold_after_step: Optional[int] = None,
    differential_noise_mult: Optional[float] = None,
) -> float:
    """
    Convert continuous passive physical channels (G_inf >= 0, G_k >= 0, tau_k > 0)
    to exact discrete PWL Boltzmann channels and compute worst-case collision diameter.

    Note on initial internal memory Y0:
      Each relaxing mode k has maximum stored stress proportional to its physical
      modulus G_k: Y0_{i,k} = Y0_frac * G_{i,k} (so an elastic mode G_k = 0 has Y0 = 0).

    If `differential_noise_mult` is set (e.g., sqrt(2) or 2.0) and len(phys_channels) == 2:
      Evaluates the physical differential readout channel y_diff = y_1 - y_2 alongside
      y_1, with differential channel noise scaled by `differential_noise_mult * delta`
      (equivalently scaling the differential channel stiffness by 1 / mult under uniform delta).
    """
    disc_channels = []
    for ch in phys_channels:
        g_inf = float(ch["G_inf"])
        gk = np.asarray(ch.get("G_k", []), dtype=np.float64)
        tk = np.asarray(ch.get("tau_k", []), dtype=np.float64)
        if len(gk) > 0:
            gt, al = compute_piecewise_linear_stiffness(gk, tk, dt)
            y0_m = float(Y0_frac) * float(np.max(gk))
        else:
            gt, al = np.array([], dtype=np.float64), np.array([], dtype=np.float64)
            y0_m = 0.0
        disc_channels.append({
            "G_inf": g_inf,
            "G_tilde": gt.tolist(),
            "alphas": al.tolist(),
            "Y0": y0_m,
        })

    if differential_noise_mult is not None and len(phys_channels) == 2:
        # Build differential channel y_diff = (y_1 - y_2) / mult (noise = mult * delta)
        c1, c2 = disc_channels[0], disc_channels[1]
        inv_m = 1.0 / float(differential_noise_mult)
        g_inf_d = (c1["G_inf"] - c2["G_inf"]) * inv_m
        gt_d = [v * inv_m for v in c1["G_tilde"]] + [-v * inv_m for v in c2["G_tilde"]]
        al_d = list(c1["alphas"]) + list(c2["alphas"])
        y0_d = max(c1["Y0"], c2["Y0"]) * inv_m
        # Combine primary anchor channel y_1 with differential reverse-creep readout y_diff
        # Check instantaneous positivity of y_diff (flip sign if needed; |y_diff| is sign-invariant)
        if g_inf_d + sum(gt_d) < 0.0:
            g_inf_d = -g_inf_d
            gt_d = [-v for v in gt_d]
        eval_chs = [c1]
        if abs(g_inf_d + sum(gt_d)) > 1e-9:
            eval_chs.append({"G_inf": g_inf_d, "G_tilde": gt_d, "alphas": al_d, "Y0": y0_d})
        disc_channels = eval_chs

    res = certify_linear_viscoelastic_collision(
        K=K, dt=dt, channels=disc_channels, delta=delta, H=H, V_max=V_max,
        target_steps=target_steps, hold_after_step=hold_after_step,
    )
    return float(res["worst_diameter"])


def run_codesign_ablation_A_to_F(
    B_G: float = 4.0,
    K: int = 4,
    dt: float = 1.0,
    delta: float = 0.2,
    H: float = 10.0,
    V_max: float = 5.0,
    Y0_frac: float = 0.5,
    tau0: float = 2.0,
    visco_floor: float = 0.25,
) -> List[Dict[str, object]]:
    """
    WP5: Controlled 6-group ablation (Group A through Group F) strictly enforcing
    continuous physical modulus budget B_G = sum_i (G_{i,inf} + sum_k G_{i,k}) = 4.0
    and thermodynamic passivity (G_{i,inf} >= 0, G_{i,k} >= 0).
    Realistic elastomer viscoelastic floor: G_{i,1} / (G_{i,inf} + G_{i,1}) >= visco_floor (0.25)
    for all viscoelastic groups A–E (Group F is the ideal purely elastic lower bound).
    """
    tau_grid = np.geomspace(0.2, 20.0, 15)
    rows: List[Dict[str, object]] = []

    # --- Group A: Raw Homogeneous Baseline (equal budget 2.0/2.0, tau0=2.0, 50/50 split) ---
    ch_A = [
        {"G_inf": 1.0, "G_k": [1.0], "tau_k": [tau0]},
        {"G_inf": 1.0, "G_k": [1.0], "tau_k": [tau0]},
    ]
    _validate_passive_continuous_channels(ch_A, B_G)
    diam_A = _eval_passive_array_diameter(ch_A, K, dt, delta, H, V_max, Y0_frac)

    # --- Group B: Gain & Static-Ratio Optimized Homogeneous Baseline (forced identical tau0) ---
    best_B = float("inf")
    best_ch_B = ch_A
    for f_ch1 in np.linspace(0.5, 0.95, 10):
        b1, b2 = B_G * f_ch1, B_G * (1.0 - f_ch1)
        for v_frac in np.linspace(visco_floor, 0.75, 6):
            cand = [
                {"G_inf": b1 * (1.0 - v_frac), "G_k": [b1 * v_frac], "tau_k": [tau0]},
                {"G_inf": b2 * (1.0 - v_frac), "G_k": [b2 * v_frac], "tau_k": [tau0]},
            ]
            _validate_passive_continuous_channels(cand, B_G)
            d = _eval_passive_array_diameter(cand, K, dt, delta, H, V_max, Y0_frac)
            if d < best_B:
                best_B = d
                best_ch_B = cand
    diam_B = best_B

    # --- Group C: Pure Timescale Heterogeneity (equal budget 2.0/2.0, fixed 50/50, optimize tau1 != tau2) ---
    best_C = float("inf")
    best_ch_C = ch_A
    for i, t1 in enumerate(tau_grid):
        for t2 in tau_grid[i + 1 :]:
            cand = [
                {"G_inf": 1.0, "G_k": [1.0], "tau_k": [float(t1)]},
                {"G_inf": 1.0, "G_k": [1.0], "tau_k": [float(t2)]},
            ]
            _validate_passive_continuous_channels(cand, B_G)
            d = _eval_passive_array_diameter(cand, K, dt, delta, H, V_max, Y0_frac)
            if d < best_C:
                best_C = d
                best_ch_C = cand
    diam_C = best_C

    # --- Group D: Positive Heterogeneous Joint Optimization (gain + static ratio + tau1 != tau2) ---
    best_D = float("inf")
    best_ch_D = best_ch_C
    tau_coarse = [0.2, 0.5, 1.5, 5.0, 20.0]
    for f_ch1 in (0.5, 0.65, 0.80, 0.90):
        b1, b2 = B_G * f_ch1, B_G * (1.0 - f_ch1)
        for vf1 in (visco_floor, 0.5):
            for vf2 in (visco_floor, 0.5):
                for t1 in tau_coarse:
                    for t2 in tau_coarse:
                        if abs(t1 - t2) < 1e-9:
                            continue
                        cand = [
                            {"G_inf": b1 * (1.0 - vf1), "G_k": [b1 * vf1], "tau_k": [t1]},
                            {"G_inf": b2 * (1.0 - vf2), "G_k": [b2 * vf2], "tau_k": [t2]},
                        ]
                        _validate_passive_continuous_channels(cand, B_G)
                        d = _eval_passive_array_diameter(cand, K, dt, delta, H, V_max, Y0_frac)
                        if d < best_D:
                            best_D = d
                            best_ch_D = cand
    diam_D = best_D

    # --- Group E: Passive Differential Reverse-Creep Realization (y_diff = y_1 - y_2) ---
    # Evaluated under BOTH sqrt(2)*delta (uncorrelated RMS) AND 2*delta (worst-case L_inf)
    best_E_rms = float("inf")
    best_E_linf = float("inf")
    best_ch_E = best_ch_D
    for f_ch1 in (0.65, 0.75, 0.85):
        b1, b2 = B_G * f_ch1, B_G * (1.0 - f_ch1)
        for t1 in (0.2, 0.5, 2.0):
            for t2 in (5.0, 20.0):
                cand = [
                    {"G_inf": b1 * (1.0 - visco_floor), "G_k": [b1 * visco_floor], "tau_k": [t1]},
                    {"G_inf": b2 * (1.0 - visco_floor), "G_k": [b2 * visco_floor], "tau_k": [t2]},
                ]
                _validate_passive_continuous_channels(cand, B_G)
                d_rms = _eval_passive_array_diameter(cand, K, dt, delta, H, V_max, Y0_frac, differential_noise_mult=math.sqrt(2.0))
                d_linf = _eval_passive_array_diameter(cand, K, dt, delta, H, V_max, Y0_frac, differential_noise_mult=2.0)
                if d_rms < best_E_rms:
                    best_E_rms = d_rms
                    best_E_linf = d_linf
                    best_ch_E = cand

    # --- Group F: Ideal Purely Elastic Memoryless Physical Limit (G_inf = B_G = 4.0, G_k = 0) ---
    ch_F = [{"G_inf": B_G, "G_k": [], "tau_k": []}]
    _validate_passive_continuous_channels(ch_F, B_G)
    diam_F = _eval_passive_array_diameter(ch_F, K, dt, delta, H, V_max, Y0_frac)

    def mk_row(gid: str, desc: str, chs: List[Dict], diam: float, noise_note: str) -> Dict[str, object]:
        comp_vs_A = float(diam_A / diam) if diam > 0 else float("inf")
        comp_vs_B = float(diam_B / diam) if diam > 0 else float("inf")
        red_vs_B_pct = 100.0 * (1.0 - diam / diam_B) if diam_B > 0 else 0.0
        return {
            "group": gid,
            "description": desc,
            "continuous_budget_BG": round(compute_array_modulus_budget(chs), 6),
            "passive_nonneg_verified": True,
            "noise_propagation": noise_note,
            "worst_collision_diameter": round(diam, 8),
            "compression_vs_GroupA": round(comp_vs_A, 4),
            "compression_vs_GroupB": round(comp_vs_B, 4),
            "reduction_vs_GroupB_pct": round(red_vs_B_pct, 2),
            "design_summary": str([(round(c["G_inf"], 3), [round(g, 3) for g in c["G_k"]], [round(t, 2) for t in c["tau_k"]]) for c in chs]),
        }

    rows.append(mk_row("Group A", "Raw Homogeneous Baseline (50/50, tau0=2.0s)", ch_A, diam_A, "1.0*delta"))
    rows.append(mk_row("Group B", "Gain/Static-Optimized Homogeneous (same tau0=2.0s)", best_ch_B, diam_B, "1.0*delta"))
    rows.append(mk_row("Group C", "Pure Timescale Heterogeneity (equal 50/50, tau1!=tau2)", best_ch_C, diam_C, "1.0*delta"))
    rows.append(mk_row("Group D", "Positive Heterogeneous Joint Co-Design (tau1!=tau2)", best_ch_D, diam_D, "1.0*delta"))
    rows.append(mk_row("Group E (RMS)", "Passive Differential Reverse-Creep (y1, y1-y2)", best_ch_E, best_E_rms, "sqrt(2)*delta"))
    rows.append(mk_row("Group E (Linf)", "Passive Differential Reverse-Creep (y1, y1-y2)", best_ch_E, best_E_linf, "2.0*delta"))
    rows.append(mk_row("Group F", "Ideal Purely Elastic Memoryless Limit (G_inf=4.0)", ch_F, diam_F, "1.0*delta"))
    return rows


def run_bilevel_minimax_spectrum(
    B_G: float = 4.0,
    n_channels: int = 4,
    dt: float = 1.0,
    delta: float = 0.2,
    tau_min: float = 0.2,
    tau_max: float = 20.0,
) -> List[Dict[str, object]]:
    """
    WP6: Bilevel Minimax optimal relaxation spectrum optimization for N=4 passive channels
    under equal continuous budget B_G / 4 = 1.0 per channel (G_inf = 0.5, G_1 = 0.5).
    Compares Theorem 1.1 Log-Uniform Spectrum vs Bilevel Minimax Optimized Spectrum
    across 3 tasks:
      1. Pure Transient Task (K=2, Y0=0.0, target_steps=[1])
      2. Pure Unknown-Initial-State Hold Task (K=6, Y0_frac=0.5, hold_after_step=1, target_steps=[6])
      3. Mixed Dual-Objective Task (K=6, Y0_frac=0.5, target_steps=[1, 6])
    """
    per_ch = B_G / float(n_channels)
    taus_log = compute_log_uniform_spectrum(tau_min, tau_max, n_channels)
    grid = np.geomspace(tau_min, tau_max, 11)

    tasks = [
        {"task": "pure_transient", "K": 2, "Y0_frac": 0.0, "hold_after": None, "steps": [1]},
        {"task": "unknown_init_hold", "K": 6, "Y0_frac": 0.5, "hold_after": 1, "steps": [6]},
        {"task": "mixed_transient_and_hold", "K": 6, "Y0_frac": 0.5, "hold_after": 1, "steps": [1, 6]},
    ]

    def eval_taus(taus_vec: Sequence[float], tcfg: Dict) -> float:
        chs = [{"G_inf": 0.5 * per_ch, "G_k": [0.5 * per_ch], "tau_k": [float(t)]} for t in taus_vec]
        return _eval_passive_array_diameter(
            chs, K=tcfg["K"], dt=dt, delta=delta, Y0_frac=tcfg["Y0_frac"],
            target_steps=tcfg["steps"], hold_after_step=tcfg["hold_after"],
        )

    out_rows: List[Dict[str, object]] = []
    for tcfg in tasks:
        d_log = eval_taus(taus_log, tcfg)
        # Bilevel coordinate-descent minimax search over sorted grid tuples (N=4)
        cur = list(taus_log)
        cur_d = d_log
        for _ in range(3):
            improved = False
            for idx in range(n_channels):
                best_t = cur[idx]
                for cand_t in grid:
                    trial = list(cur)
                    trial[idx] = float(cand_t)
                    d_tr = eval_taus(trial, tcfg)
                    if d_tr < cur_d - 1e-12:
                        cur_d = d_tr
                        best_t = float(cand_t)
                        improved = True
                cur[idx] = best_t
            if not improved:
                break
        cur_sorted = sorted(cur)
        gain_pct = 100.0 * (1.0 - cur_d / d_log) if d_log > 0 else 0.0
        out_rows.append({
            "task": tcfg["task"],
            "n_channels": n_channels,
            "continuous_budget_BG": B_G,
            "log_uniform_taus": [round(float(t), 3) for t in taus_log],
            "log_uniform_diameter": round(d_log, 8),
            "bilevel_minimax_taus": [round(float(t), 3) for t in cur_sorted],
            "bilevel_minimax_diameter": round(cur_d, 8),
            "improvement_vs_log_uniform_pct": round(gain_pct, 2),
        })
    return out_rows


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
    """Backward-compatible wrapper invoking continuous-modulus passive co-design."""
    ablation = run_codesign_ablation_A_to_F(B_G=B_G, K=K, dt=dt, delta=delta, H=H, V_max=V_max)
    d_homo = ablation[0]["worst_collision_diameter"]
    d_het = ablation[3]["worst_collision_diameter"]
    return {
        "B_G": float(B_G),
        "n_channels": n_channels,
        "optimal_taus": compute_log_uniform_spectrum(tau_min, tau_max, max(1, n_channels)).tolist(),
        "homo_worst_diameter": d_homo,
        "hetero_worst_diameter": d_het,
        "minimax_compression_ratio": float(d_homo / d_het) if d_het > 0 else 1.0,
        "worst_case_risk_reduction_pct": 100.0 * (1.0 - d_het / d_homo) if d_homo > 0 else 0.0,
        "budget_used": float(B_G),
    }
