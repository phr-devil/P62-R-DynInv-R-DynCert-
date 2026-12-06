"""
P62 V2.1 P0 Audit Regression Suite (E01-E04, L01-L02)
=====================================================
Independent executable regression tests covering all 8 Appendix-A P0 counterexamples
identified in the deep code audit of commit 753b05f:

  1. E01a: Hard-saturation ambiguity band [S-r, S+r] must use exact union lower bound u >= y-r
           (y=0.95, S=1.0, r=0.1 must include u=0.85, NOT u>=0.90).
  2. E01b: Physically infeasible hard-saturation observation y-r > S (y=2.0, S=1.0, r=0.1)
           must return feasible=False, abstained=True.
  3. E02a: Fixed-p1 certification must optimize both max(p1-p2) and max(p2-p1)
           (p1_fixed=[0,0], G_inf=1, delta=0.1 -> worst_diameter == 0.2, NOT 0.0).
  4. E02b: Joint-calibration fixed-p1 certification must check both directions
           (p1_fixed=[0,1], rho=0.1, delta=0 -> exact 2/9 = 0.222222222222222,
           capturing p2=11/9 > p1=1 in addition to p2=9/11 < p1=1).
  5. E03 : Joint-calibration witness must satisfy a TIME-INVARIANT constant gain pair
           (g1, g2) in [1-rho, 1+rho]^2 across all steps (K=3 time-varying-gain trap
           where per-step LP yields 0.75 but no constant (g1, g2) exists -> UNRESOLVED,
           witness_valid=False).
  6. E04 : Multiplicative rho preimage for negative unloading signal u < 0 must NOT invert
           interval endpoints and must contain ground-truth p.
  7. L01 : Legacy solve_r_dyn_inv_enclosure_lp with causal_window and z0_bounds=(0,0)
           must use reachable entry state bounds at s > 0 (must not exclude true p=1).
  8. L02 : Legacy solve_r_dyn_inv_enclosure_lp with causal_window must be strictly causal:
           mutating any future observation Y[:, t] (t > k) must produce bit-for-bit identical
           [p_lb[k], p_ub[k]] at step k.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from r_dyn_cert import certify_linear_viscoelastic_collision
from r_dyn_inv_solver import (
    compute_piecewise_linear_stiffness,
    solve_pwl_set_inversion_lp,
    solve_r_dyn_inv_enclosure_lp,
)
from visco_codesign import compute_geometric_channel_count


def forward_viscoelastic_pwl(p: np.ndarray, G_inf: float, G_tilde: List[float], alphas: List[float]) -> np.ndarray:
    """Independent piecewise-linear exact Boltzmann forward simulator."""
    K = len(p) - 1
    u = np.zeros(K + 1, dtype=float)
    s = np.zeros(len(G_tilde), dtype=float)
    u[0] = G_inf * p[0]
    for n in range(1, K + 1):
        dp = p[n] - p[n - 1]
        for m in range(len(G_tilde)):
            s[m] = alphas[m] * s[m] + G_tilde[m] * dp
        u[n] = G_inf * p[n] + float(np.sum(s))
    return u


def _rec(test_id: str, passed: bool, detail: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": test_id, "passed": bool(passed), "detail": detail}


def test_e01a_saturation_ambiguity_union() -> Dict[str, Any]:
    """y=0.95, S=1.0, r=0.1 -> exact preimage is u >= 0.85, must include p=0.85."""
    ch = [{"G_inf": 1.0, "G_tilde": [], "alphas": [], "S": 1.0}]
    # K=1, k_start=1 -> y_obs has shape (1, 1) corresponding to n=1
    Y = np.array([[0.95]])
    res = solve_pwl_set_inversion_lp(
        y_obs=Y,
        K=1,
        dt=1.0,
        channels=ch,
        delta=0.1,
        H=5.0,
        V_max=5.0,
        p0_fixed=0.0,
        k_start=1,
        eval_steps=[1],
    )
    lb = float(res["p_lb"][1])
    ub = float(res["p_ub"][1])
    feasible = bool(res["feasible"])
    ok = feasible and (abs(lb - 0.85) < 1e-9) and (ub >= 5.0 - 1e-9) and (lb <= 0.85 + 1e-9)
    return _rec("E01a-SAT-UNION-LB", ok, {"feasible": feasible, "p_lb": lb, "p_ub": ub, "expected_lb": 0.85})


def test_e01b_saturation_infeasible_above_ceiling() -> Dict[str, Any]:
    """y=2.0, S=1.0, r=0.1 -> y - r = 1.9 > S=1.0, physically impossible -> feasible=False, abstained=True."""
    ch = [{"G_inf": 1.0, "G_tilde": [], "alphas": [], "S": 1.0}]
    Y = np.array([[2.0]])
    res = solve_pwl_set_inversion_lp(
        y_obs=Y,
        K=1,
        dt=1.0,
        channels=ch,
        delta=0.1,
        H=5.0,
        V_max=5.0,
        p0_fixed=0.0,
        k_start=1,
        eval_steps=[1],
    )
    feasible = bool(res["feasible"])
    abstained = bool(np.all(res["abstained"]))
    ok = (not feasible) and abstained
    return _rec("E01b-SAT-INFEASIBLE", ok, {"feasible": feasible, "abstained": abstained})


def test_e02a_fixed_p1_bilateral_zero() -> Dict[str, Any]:
    """p1_fixed=[0, 0], G_inf=1, delta=0.1 -> p2=[0, 0.2] gives worst_diameter=0.2 (not 0.0)."""
    ch = [{"G_inf": 1.0, "G_tilde": [], "alphas": []}]
    cert = certify_linear_viscoelastic_collision(
        K=1,
        dt=1.0,
        channels=ch,
        delta=0.1,
        H=5.0,
        V_max=5.0,
        rho=0.0,
        eps_req=0.15,
        p1_fixed=np.array([0.0, 0.0]),
        target_steps=[1],
    )
    diam = float(cert["worst_diameter"])
    ok = (abs(diam - 0.2) < 1e-12) and (cert["status"] == "COLLISION")
    return _rec(
        "E02a-FIXED-P1-BILATERAL",
        ok,
        {"worst_diameter": diam, "expected": 0.2, "status": cert["status"], "witness_p2": cert["witness_p2"].tolist()},
    )


def test_e02b_fixed_p1_joint_cal_exact_2_9() -> Dict[str, Any]:
    """p1_fixed=[0, 1], rho=0.1, delta=0, joint mode -> exact 2/9 (p2=11/9 > p1=1)."""
    ch = [{"G_inf": 1.0, "G_tilde": [], "alphas": []}]
    cert = certify_linear_viscoelastic_collision(
        K=1,
        dt=1.0,
        channels=ch,
        delta=0.0,
        H=5.0,
        V_max=5.0,
        rho=0.1,
        eps_req=0.2,
        p1_fixed=np.array([0.0, 1.0]),
        calibration_mode="joint",
        target_steps=[1],
    )
    exact = float(Fraction(2, 9))
    diam = float(cert["worst_diameter"])
    p2_val = float(cert["witness_p2"][1])
    g1 = cert.get("witness_g1")
    g2 = cert.get("witness_g2")
    ok = (
        abs(diam - exact) < 1e-12
        and abs(p2_val - float(Fraction(11, 9))) < 1e-12
        and bool(cert.get("witness_valid", False))
        and cert["status"] == "COLLISION"
        and g1 is not None
        and g2 is not None
        and abs(float(g1) * 1.0 - float(g2) * p2_val) < 1e-10
    )
    return _rec(
        "E02b-FIXED-P1-JOINT-2-9",
        ok,
        {
            "worst_diameter": diam,
            "expected": exact,
            "witness_p2_1": p2_val,
            "witness_g1": g1,
            "witness_g2": g2,
            "status": cert["status"],
        },
    )


def test_e03_joint_cal_time_invariant_gain_trap() -> Dict[str, Any]:
    """
    K=3 joint-calibration trap where per-step envelope allows p1=[0, 1, 0, 1] and p2=[0, 1.25, 0, 0.75]
    (or similar sign-reversing gains: step 1 needs g1/g2 = 1.25 > 1, step 3 needs g1/g2 = 0.75 < 1),
    which CANNOT be realized by any constant (g1, g2) in [1-rho, 1+rho]^2.
    We construct an exact 2-step (K=2) elastic case with G_inf=1, rho=0.2, delta=0.0,
    p1_fixed=[0, 1, 1], H=2, V_max=2, and also verify a K=3 fixed-p1 trap where
    p1=[0, 1.0, 0.5, 1.0] or general search with delta=0, rho=0.2, H=3, V_max=3.
    Specifically: with G_inf=1, delta=0, rho=0.2, p1_fixed=[0, 1, 1] has constant ratio
    g1/g2 in [0.8/1.2, 1.2/0.8] = [2/3, 3/2], so at step 1 p2=1.5 is realizable.
    To force a time-varying-gain trap on target_step=1:
    Use 2 channels or a step where u1[1]>0 and u1[2]>0 while we require p2 to swing opposite,
    OR directly use the Appendix-A K=3 viscoelastic counterexample:
      G_inf=1, G_tilde=[1], alpha=[0.5], rho=0.2, delta=0.0, H=2.0, V_max=2.0, target_steps=[2].
    Let's test BOTH:
      (i)  The Appendix-A K=3 viscoelastic instance (verify if status=="COLLISION", constant (g1,g2) MUST hold);
      (ii) A guaranteed-UNRESOLVED constructive trap: 1 channel, K=2, G_inf=1, G_tilde=[], delta=0.0, rho=0.2,
           p1_fixed=[0, 1.0, 1.0], H=1.5, V_max=0.6, target_steps=[1].
           Wait: if V_max=0.6 and p2[0]=0, p2[1] <= 0.6 < 2/3, infeasible.
           Instead: p1_fixed=[0, 1.0, 1.0], H=2.0, V_max=2.0, with 2 channels:
             Ch1: G_inf=1, G_tilde=[2], alpha=[0.5]  -> u1_ch1 = [0, 3.0, 2.0]
             Ch2: G_inf=1, G_tilde=[0], alpha=[]     -> u1_ch2 = [0, 1.0, 1.0]
           Wait: in joint mode the outer LP lets p2[1]=1.5, p2[2]=0.6667!
           Let's check: with G_inf=1, G_tilde=[], rho=0.2, delta=0.0, p1_fixed=[0, 1.0, 0.5],
           H=2.0, V_max=2.0, target_steps=[1]:
           At step 1, outer LP maximizes p2[1] - p1[1] -> p2[1] = 1.5 (requires g1/g2 = 1.5).
           At step 2, outer LP can set p2[2] = 0.3333 (requires g1/g2 = 2/3) — wait, p2[2]=0.75 ALSO satisfies
           constant g1/g2 = 1.5! So to forbid p2[2]=0.75, cap H or V_max:
           Set p1_fixed=[0, 1.0, 1.5], H=1.6, V_max=1.6, target_steps=[1]:
           - Step 1: p2[1] = 1.5 requires g1/g2 = 1.5.
           - Then Step 2 MUST have p2[2] = (g1/g2)*p1[2] = 1.5 * 1.5 = 2.25 > H = 1.6! IMPOSSIBLE for constant (g1,g2)!
           - Yet per-step envelope LP allows p2[1]=1.5 (g1/g2=1.5) AND p2[2]=1.0 (g1/g2=2/3 <= H=1.6)!
           - Therefore outer LP outputs p2=[0, 1.5, 1.0] (D_upper = 0.5), which FAILS the constant-(g1,g2) check!
           - So solver MUST reject it as UNRESOLVED with witness_valid=False!
    """
    ch = [{"G_inf": 1.0, "G_tilde": [], "alphas": []}]
    # Constructive guaranteed time-varying-gain trap:
    # p1_fixed=[0, 1.0, 1.5], H=1.6, V_max=1.6, rho=0.2, delta=0.0, target_steps=[1]
    cert = certify_linear_viscoelastic_collision(
        K=2,
        dt=1.0,
        channels=ch,
        delta=0.0,
        H=1.6,
        V_max=1.6,
        rho=0.2,
        eps_req=0.45,  # > max constant-gain sep at step 1 (= 1.6/1.5 - 1 = 0.0667), < outer LP 0.5
        p1_fixed=np.array([0.0, 1.0, 1.5]),
        calibration_mode="joint",
        target_steps=[1],
    )
    ok_trap = (
        cert["status"] == "UNRESOLVED"
        and (not bool(cert.get("witness_valid", True)))
        and float(cert["D_upper"]) >= 0.499
        and float(cert["D_lower"]) == 0.0
    )

    # Also test a multi-step viscoelastic free-p1 instance: if COLLISION, constant (g1,g2) MUST be valid.
    ch_v = [{"G_inf": 1.0, "G_tilde": [1.0], "alphas": [0.5]}]
    cert_v = certify_linear_viscoelastic_collision(
        K=3,
        dt=1.0,
        channels=ch_v,
        delta=0.0,
        H=2.0,
        V_max=2.0,
        rho=0.2,
        eps_req=0.5,
        calibration_mode="joint",
        target_steps=[1, 2, 3],
    )
    ok_visco = True
    if cert_v["status"] == "COLLISION":
        g1 = cert_v.get("witness_g1")
        g2 = cert_v.get("witness_g2")
        u1 = forward_viscoelastic_pwl(cert_v["witness_p1"], 1.0, [1.0], [0.5])
        u2 = forward_viscoelastic_pwl(cert_v["witness_p2"], 1.0, [1.0], [0.5])
        max_res = float(np.max(np.abs(float(g1) * u1[1:] - float(g2) * u2[1:])))
        ok_visco = (
            bool(cert_v.get("witness_valid", False))
            and (0.8 - 1e-9 <= float(g1) <= 1.2 + 1e-9)
            and (0.8 - 1e-9 <= float(g2) <= 1.2 + 1e-9)
            and max_res <= 1e-8
        )

    return _rec(
        "E03-JOINT-CONST-GAIN",
        ok_trap and ok_visco,
        {
            "trap_status": cert["status"],
            "trap_witness_valid": cert.get("witness_valid"),
            "trap_D_upper": float(cert["D_upper"]),
            "trap_D_lower": float(cert["D_lower"]),
            "visco_status": cert_v["status"],
            "visco_ok": ok_visco,
        },
    )


def test_e04_negative_u_multiplicative_rho() -> Dict[str, Any]:
    """Negative viscoelastic unloading u < 0 with use_multiplicative_rho=True must contain true p."""
    # Fast unloading creates negative stress u[2] < 0 when G_tilde > G_inf
    ch = [{"G_inf": 0.5, "G_tilde": [2.0], "alphas": [0.8]}]
    p_true = np.array([0.0, 2.0, 0.1, 0.1])
    u_true = forward_viscoelastic_pwl(p_true, 0.5, [2.0], [0.8])
    assert u_true[2] < -0.5, f"Expected negative u[2], got {u_true[2]}"

    rho = 0.1
    g_true = 1.0 + rho  # worst-case upper gain on negative u
    Y = np.array([g_true * u_true[1:]])  # shape (1, 3) for k_start=1

    res = solve_pwl_set_inversion_lp(
        y_obs=Y,
        K=3,
        dt=1.0,
        channels=ch,
        delta=0.05,
        H=3.0,
        V_max=3.0,
        p0_fixed=0.0,
        k_start=1,
        rho=rho,
        use_multiplicative_rho=True,
        eval_steps=[1, 2, 3],
    )
    all_feas = bool(res["feasible"])
    p_lb = res["p_lb"][1:]
    p_ub = res["p_ub"][1:]
    covered = bool(np.all((p_lb - 1e-9 <= p_true[1:]) & (p_true[1:] <= p_ub + 1e-9)))
    ok = all_feas and covered
    return _rec(
        "E04-NEG-U-MULT-RHO",
        ok,
        {
            "u_true": u_true.tolist(),
            "p_true": p_true[1:].tolist(),
            "p_lb": p_lb.tolist(),
            "p_ub": p_ub.tolist(),
            "all_feasible": all_feas,
            "covered": covered,
        },
    )


def test_l01_legacy_window_reachable_state() -> Dict[str, Any]:
    """Legacy solve_r_dyn_inv_enclosure_lp with causal_window and z0_bounds=(0,0) must cover true p=1 at s>0."""
    # Single-mode ZOH viscoelastic system: z[k] = alpha*z[k-1] + (1-alpha)*p[k], y[k] = g0*p[k] + (g_pos-g_neg)*z[k]
    dt = 1.0
    tau = -1.0 / np.log(0.8)  # so alpha = exp(-dt/tau) = 0.8
    channels = [{"g0": 1.0, "g_pos": [1.0], "g_neg": [0.0], "b": 0.0}]
    n_steps = 12
    p_true = np.ones(n_steps)  # constant p=1 from step 0
    z = 0.0
    y = np.zeros((1, n_steps))
    for k in range(n_steps):
        z = 0.8 * z + 0.2 * p_true[k]
        y[0, k] = 1.0 * p_true[k] + 1.0 * z

    res = solve_r_dyn_inv_enclosure_lp(
        y_meas=y,
        dt=dt,
        taus=[tau],
        channels=channels,
        delta_per_channel=[0.05],
        p_bounds=(0.0, 2.0),
        z0_bounds=(0.0, 0.0),
        allow_abstain=True,
        causal_window=4,
    )
    # At step k=10 (s = 7 > 0), true z[7] is ~0.83 != 0; old code forced z[s] in (0,0) and became infeasible / excluded p=1
    k = 10
    lb = float(res["p_lb"][k])
    ub = float(res["p_ub"][k])
    feas = bool(np.isfinite(lb) and np.isfinite(ub))
    ok = feas and (lb <= 1.0 + 1e-8) and (ub >= 1.0 - 1e-8)
    return _rec(
        "L01-WINDOW-REACHABLE-STATE",
        ok,
        {"step": k, "feasible": feas, "p_lb": lb, "p_ub": ub, "p_true": 1.0},
    )


def test_l02_legacy_window_strict_causality() -> Dict[str, Any]:
    """Mutating future Y[:, t] (t > k) must give bit-for-bit identical [p_lb[k], p_ub[k]] in windowed mode."""
    dt = 1.0
    tau = -1.0 / np.log(0.7)  # alpha = 0.7
    channels = [{"g0": 1.0, "g_pos": [0.8], "g_neg": [0.0], "b": 0.0}]
    n_steps = 10
    p_true = np.linspace(0.0, 1.5, n_steps)
    z = 0.0
    y1 = np.zeros((1, n_steps))
    for k in range(n_steps):
        z = 0.7 * z + 0.3 * p_true[k]
        y1[0, k] = 1.0 * p_true[k] + 0.8 * z

    y2 = y1.copy()
    # Corrupt future observations beyond k=4 with physically impossible spike (would make global LP infeasible!)
    y2[0, 5:] = 999.0

    r1 = solve_r_dyn_inv_enclosure_lp(
        y_meas=y1, dt=dt, taus=[tau], channels=channels,
        delta_per_channel=[0.05], p_bounds=(0.0, 2.0), z0_bounds=(0.0, 0.0),
        allow_abstain=True, causal_window=4,
    )
    r2 = solve_r_dyn_inv_enclosure_lp(
        y_meas=y2, dt=dt, taus=[tau], channels=channels,
        delta_per_channel=[0.05], p_bounds=(0.0, 2.0), z0_bounds=(0.0, 0.0),
        allow_abstain=True, causal_window=4,
    )
    # Steps 0..4 must be bit-for-bit identical and finite
    lb_exact = bool(np.array_equal(r1["p_lb"][:5], r2["p_lb"][:5]))
    ub_exact = bool(np.array_equal(r1["p_ub"][:5], r2["p_ub"][:5]))
    all_fin = bool(np.all(np.isfinite(r1["p_lb"][:5])) and np.all(np.isfinite(r1["p_ub"][:5])))
    ok = lb_exact and ub_exact and all_fin
    return _rec(
        "L02-WINDOW-STRICT-CAUSAL",
        ok,
        {
            "lb_exact_equal": lb_exact,
            "ub_exact_equal": ub_exact,
            "all_finite_prefix": all_fin,
            "max_lb_diff": float(np.max(np.abs(r1["p_lb"][:5] - r2["p_lb"][:5]))),
            "max_ub_diff": float(np.max(np.abs(r1["p_ub"][:5] - r2["p_ub"][:5]))),
        },
    )


def test_62t_e06_s0_three_regimes() -> Dict[str, Any]:
    """
    62-T E06: Distinguish S0 Setting 1 (pure constant bias, zero init, k_start=1) vs
    Setting 2 (pure decaying initial state, zero bias, k_start=1):
      - Setting 1: p2[n] = (2*B0/G_inf) * (1 - (G_tilde/A) * r^(n-1)), A = G_inf + G_tilde, r = (G_inf*alpha + G_tilde)/A
      - Setting 2: p2[n] = (2*Y0*alpha/A) * r^(n-1)  (bounded cumulative impulse when G_inf > 0)
    """
    K = 5
    G_inf, G_t, al = 1.0, 1.0, 0.5
    A = G_inf + G_t
    r = (G_inf * al + G_t) / A
    B0, Y0 = 0.2, 0.5

    # Setting 1: pure bias, Y0=0, delta=0, p1=0
    c_bias = certify_linear_viscoelastic_collision(
        K=K, dt=1.0, channels=[{"G_inf": G_inf, "G_tilde": [G_t], "alphas": [al], "B0": B0, "Y0": 0.0}],
        delta=0.0, H=5.0, V_max=5.0, p1_fixed=np.zeros(K + 1), target_steps=[K],
    )
    exact_bias_K = (2.0 * B0 / G_inf) * (1.0 - (G_t / A) * (r ** (K - 1)))
    err_bias = abs(float(c_bias["worst_diameter"]) - exact_bias_K)

    # Setting 2: pure decaying initial state, B0=0, delta=0, p1=0
    c_init = certify_linear_viscoelastic_collision(
        K=K, dt=1.0, channels=[{"G_inf": G_inf, "G_tilde": [G_t], "alphas": [al], "B0": 0.0, "Y0": Y0}],
        delta=0.0, H=5.0, V_max=5.0, p1_fixed=np.zeros(K + 1), target_steps=[1],
    )
    exact_init_1 = (2.0 * Y0 * al / A) * (r ** 0)
    err_init = abs(float(c_init["worst_diameter"]) - exact_init_1)

    ok = (err_bias < 1e-12) and (err_init < 1e-12)
    return _rec(
        "62T-E06-S0-REGIMES",
        ok,
        {"exact_bias_K": exact_bias_K, "err_bias": err_bias, "exact_init_1": exact_init_1, "err_init": err_init},
    )


def test_62t_e07_t11_ramp_hold_impulse() -> Dict[str, Any]:
    """
    62-T E07: Verify T1.1 ramp-hold overshoot Delta_P = 4/35 and achievable impulse lower bound
    I_ramp(6) = 909/4480 (strictly smaller than constant-2*delta-output impulse 0.435595703125).
    Parameters: dt=1/2, K=6, n_r=2, G_inf=3/2, G_tilde=3/2, alpha=1/2, r=3/4, delta=3/20.
    """
    dt = Fraction(1, 2)
    K = 6
    n_r = 2
    G_inf = Fraction(3, 2)
    G_t = Fraction(3, 2)
    al = Fraction(1, 2)
    A = G_inf + G_t  # 3
    r = (G_inf * al + G_t) / A  # 3/4
    delta = Fraction(3, 20)

    # Exact ramp-hold overshoot Delta_P = 4/35 (matches peak of 2-step ramp then hold with |Delta u| <= 2*delta)
    # Ramp steps n=1..n_r: p[n] = (n/n_r)*dP; for n > n_r: relaxation keeps u[n] = 0 -> p[n] = p[n_r] * r^(n - n_r)
    # Wait: check exact u[n] under p_ramp = [0, dP/2, dP, dP*r, dP*r^2, dP*r^3, dP*r^4]
    # u[1] = A*(dP/2) = (3/2)*dP
    # u[2] = G_inf*dP + G_t*(dP/2)*al + G_t*(dP/2) = (3/2 + 3/8 + 3/4)*dP = (21/8)*dP
    # Setting u[2] = 2*delta = 3/10 => dP = (3/10) / (21/8) = 24/210 = 4/35!
    dP = (2 * delta) / (G_inf + G_t * (Fraction(1, 2) * al + Fraction(1, 2)))
    assert dP == Fraction(4, 35)

    p_ramp = [Fraction(0)] * (K + 1)
    p_ramp[1] = dP / 2
    p_ramp[2] = dP
    for n in range(n_r + 1, K + 1):
        p_ramp[n] = dP * (r ** (n - n_r))

    # Verify ramp-hold trajectory is strictly indistinguishable: |u_ramp[n]| <= 2*delta for all n=1..K
    s_cur = Fraction(0)
    u_ramp = [Fraction(0)] * (K + 1)
    for n in range(1, K + 1):
        s_cur = al * s_cur + G_t * (p_ramp[n] - p_ramp[n - 1])
        u_ramp[n] = G_inf * p_ramp[n] + s_cur
    ramp_feasible = all(abs(u_ramp[n]) <= 2 * delta for n in range(1, K + 1))

    # Discrete impulse sum I(K) = dt * sum_{n=1}^K p[n]
    I_ramp = dt * sum(p_ramp[1 : K + 1])

    # Constant output difference u[n] = 2*delta for all n=1..K (achieves strictly larger impulse)
    p_const = [Fraction(0)] * (K + 1)
    s_c = Fraction(0)
    for n in range(1, K + 1):
        p_const[n] = (2 * delta + G_t * p_const[n - 1] - al * s_c) / A
        s_c = al * s_c + G_t * (p_const[n] - p_const[n - 1])
    I_const = dt * sum(p_const[1 : K + 1])

    ok = (
        ramp_feasible
        and dP == Fraction(4, 35)
        and I_ramp == Fraction(909, 4480)
        and abs(float(I_const) - 0.435595703125) < 1e-12
        and I_const > I_ramp
    )
    return _rec(
        "62T-E07-T11-IMPULSE",
        ok,
        {
            "Delta_P": str(dP),
            "I_ramp_6": str(I_ramp),
            "I_ramp_float": float(I_ramp),
            "I_const_2delta_float": float(I_const),
        },
    )


def test_62t_e10_alpha_endpoints() -> Dict[str, Any]:
    """62-T E10: alpha(tau)=exp(-dt/tau) increasing in tau -> alpha_min <= alpha_max & N_min >= 1."""
    res = compute_geometric_channel_count(dt=1.0, tau_min=0.2, tau_max=20.0, delta_alpha_req=0.5)
    ok = (
        abs(res["alpha_min"] - np.exp(-5.0)) < 1e-15
        and abs(res["alpha_max"] - np.exp(-0.05)) < 1e-15
        and res["alpha_min"] < res["alpha_max"]
        and res["N_min"] >= 1
    )
    return _rec("62T-E10-ALPHA-ENDPOINTS", ok, res)


def test_std_v21_true_hetero() -> Dict[str, Any]:
    """
    62-T WP6 Benchmark STD-V21-TRUE-HETERO:
    Continuous physical modulus budget B_G = 2.0 (pure Maxwell 2-channel: G_inf=0, G_{1,1}=1, G_{1,2}=1),
    K=3, dt=1.0, H=10.0, V_max=5.0, Y0=0.5, delta=0.1.
    Heterogeneous tau = (0.5, 4.0) MUST strictly beat:
      (1) freely optimized homogeneous common tau0 in [0.2, 20.0]s, AND
      (2) single-channel ablations (Ch1-only and Ch2-only).
    """
    K, dt, H, V_max, Y0, delta = 3, 1.0, 10.0, 5.0, 0.5, 0.1

    def mk_ch(tau: float) -> Dict[str, Any]:
        gt, al = compute_piecewise_linear_stiffness(1.0, tau, dt)
        return {"G_inf": 0.0, "G_tilde": [gt], "alphas": [al], "Y0": Y0}

    def eval_chs(chs: List[Dict[str, Any]]) -> float:
        cert = certify_linear_viscoelastic_collision(
            K=K, dt=dt, channels=chs, delta=delta, H=H, V_max=V_max, target_steps=list(range(1, K + 1)),
        )
        return float(cert["worst_diameter"])

    ch_fast = mk_ch(0.5)
    ch_slow = mk_ch(4.0)
    diam_hetero = eval_chs([ch_fast, ch_slow])
    diam_ch1_only = eval_chs([ch_fast])
    diam_ch2_only = eval_chs([ch_slow])

    # Search homogeneous common tau0 over fine grid in [0.2, 20.0]s
    tau_grid = np.geomspace(0.2, 20.0, 40)
    best_homo_d = float("inf")
    best_homo_tau = 0.0
    for t0 in tau_grid:
        c = mk_ch(float(t0))
        d = eval_chs([c, c])
        if d < best_homo_d:
            best_homo_d = d
            best_homo_tau = float(t0)

    ok = (
        diam_hetero < best_homo_d - 1e-6
        and diam_hetero < diam_ch1_only - 1e-6
        and diam_hetero < diam_ch2_only - 1e-6
    )
    return _rec(
        "STD-V21-TRUE-HETERO",
        ok,
        {
            "diam_hetero_0p5_4p0": round(diam_hetero, 8),
            "best_homo_diam": round(best_homo_d, 8),
            "best_homo_tau": round(best_homo_tau, 4),
            "diam_ch1_only_0p5": round(diam_ch1_only, 8),
            "diam_ch2_only_4p0": round(diam_ch2_only, 8),
            "reduction_vs_best_homo_pct": round(100.0 * (1.0 - diam_hetero / best_homo_d), 2),
        },
    )


def main() -> int:
    tests = [
        test_e01a_saturation_ambiguity_union,
        test_e01b_saturation_infeasible_above_ceiling,
        test_e02a_fixed_p1_bilateral_zero,
        test_e02b_fixed_p1_joint_cal_exact_2_9,
        test_e03_joint_cal_time_invariant_gain_trap,
        test_e04_negative_u_multiplicative_rho,
        test_l01_legacy_window_reachable_state,
        test_l02_legacy_window_strict_causality,
        test_62t_e06_s0_three_regimes,
        test_62t_e07_t11_ramp_hold_impulse,
        test_62t_e10_alpha_endpoints,
        test_std_v21_true_hetero,
    ]
    results: List[Dict[str, Any]] = []
    for fn in tests:
        results.append(fn())

    n_pass = sum(1 for r in results if r["passed"])
    n_total = len(results)
    print("=" * 72)
    print(f"P62 V2.1 P0 AUDIT REGRESSION GATE: {n_pass}/{n_total} PASSED")
    print("=" * 72)
    for r in results:
        tag = "PASS" if r["passed"] else "FAIL"
        print(f"  [{tag}] {r['id']:28s} | {json.dumps(r['detail'], default=str)}")
    print("=" * 72)

    out_dir = ROOT / "runs" / "v21_audit_closure"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "p0_regression_results.json", "w", encoding="utf-8") as f:
        json.dump({"n_passed": n_pass, "n_total": n_total, "all_passed": n_pass == n_total, "tests": results}, f, indent=2)

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    raise SystemExit(main())
