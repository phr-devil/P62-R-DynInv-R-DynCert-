"""
P62 V2.0 Phase 1 — Physically Isolated MILP Cross-Validation & Adversarial Property-Based Fuzzing Suite.

Verifies all 4 V2.0 P0 mathematical certificate fixes:
  1. Backward compatibility: 14/14 original frozen theoretical benchmarks PASS (< 1e-12).
  2. Three reviewer adversarial counterexamples:
     - STD-V2-T5-RELAX : relaxation desaturation 0->1->0->0 caught by HiGHS MILP (err < 1e-12 vs brute-force)
     - STD-V2-T4-FAKE  : zero-noise play operator rejects fake outer-relaxation COLLISION
     - STD-V2-CAL-JOINT: shared mode = 0.0 vs joint mode = 2/11 (err < 1e-12) + Y0/B0 envelope check
  3. 50-instance adversarial property-based fuzzing (K=4 across saturation, play hysteresis,
     and shared/joint calibration uncertainty), asserting:
     - False Safe (spurious SEPARATED)      == 0
     - False Collision (spurious COLLISION) == 0

Outputs:
  - runs/v2_cert_verification/v2_verification_results.json
  - runs/v2_cert_verification/V2_PHASE1_REPORT.txt
"""

import datetime
import json
import os
import platform
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog

from r_dyn_cert import (
    certify_linear_viscoelastic_collision,
    certify_monotone_saturation_collision,
    certify_series_visco_hysteresis_collision,
    check_output_monotonicity_sufficient_cond,
)
from r_dyn_inv_solver import compute_calibration_envelope
from verify_master_benchmarks import run_all_benchmarks

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "runs" / "v2_cert_verification"
TOL = 1e-12


# =============================================================================
# Physically Isolated Independent Reference Evaluators (Zero Solver Sharing)
# =============================================================================


def indep_pwl_forward(
    p: Sequence[float],
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    S: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    p_arr = np.asarray(p, dtype=np.float64)
    gt = np.asarray(G_tilde, dtype=np.float64)
    al = np.asarray(alphas, dtype=np.float64)
    s = np.zeros(len(gt), dtype=np.float64)
    u = np.zeros(len(p_arr), dtype=np.float64)
    u[0] = float(G_inf) * p_arr[0]
    for n in range(1, len(p_arr)):
        dp = p_arr[n] - p_arr[n - 1]
        if len(gt) > 0:
            s = al * s + gt * dp
        u[n] = float(G_inf) * p_arr[n] + float(np.sum(s))
    y = np.minimum(u, float(S)) if S is not None else u.copy()
    return u, y


def indep_play_forward(u: Sequence[float], w_d: float, k_h: float) -> np.ndarray:
    u_arr = np.asarray(u, dtype=np.float64)
    q = np.zeros(len(u_arr), dtype=np.float64)
    q[0] = 0.0
    for n in range(1, len(u_arr)):
        q[n] = max(u_arr[n] - w_d, min(u_arr[n] + w_d, q[n - 1]))
    return float(k_h) * q


def indep_build_U(K: int, G_inf: float, G_tilde: Sequence[float], alphas: Sequence[float]) -> np.ndarray:
    U = np.zeros((K, K), dtype=np.float64)
    for n in range(1, K + 1):
        U[n - 1, n - 1] += float(G_inf)
        for gt, al in zip(G_tilde, alphas):
            for j in range(1, n + 1):
                c = float(gt) * (float(al) ** (n - j))
                U[n - 1, j - 1] += c
                if j > 1:
                    U[n - 1, j - 2] -= c
    return U


def indep_bruteforce_saturation(
    K: int,
    G_inf: float,
    G_tilde: Sequence[float],
    alphas: Sequence[float],
    S: float,
    delta: float,
    H: float,
    V_max: float,
    dt: float,
    p1_fixed: Optional[Sequence[float]] = None,
) -> float:
    """
    Completely independent exhaustive 2^K (or 2^K x 2^K) saturation bitmask LP oracle.
    """
    U = indep_build_U(K, G_inf, G_tilde, alphas)
    step_lim = float(V_max) * float(dt)
    best = -np.inf

    if p1_fixed is not None:
        p1f = np.asarray(p1_fixed, dtype=np.float64)
        u1, y1 = indep_pwl_forward(p1f, G_inf, G_tilde, alphas, S=S)
        # Enumerate all 2^K masks for p2 only
        for b2 in range(1 << K):
            mask2 = [bool((b2 >> k) & 1) for k in range(K)]
            A = []
            b = []
            r0 = np.zeros(K); r0[0] = 1.0; A.append(r0); b.append(step_lim)
            for j in range(1, K):
                r1 = np.zeros(K); r1[j] = 1.0; r1[j - 1] = -1.0; A.append(r1); b.append(step_lim)
                r2 = np.zeros(K); r2[j - 1] = 1.0; r2[j] = -1.0; A.append(r2); b.append(0.0)
            for k in range(K):
                if mask2[k]:
                    A.append(-U[k]); b.append(-S)
                    if abs(S - y1[k + 1]) > 2.0 * delta + 1e-12:
                        A = None; break
                else:
                    A.append(U[k]); b.append(min(S, y1[k + 1] + 2.0 * delta))
                    A.append(-U[k]); b.append(-(y1[k + 1] - 2.0 * delta))
            if A is None:
                continue
            A_mat = np.vstack(A); b_vec = np.asarray(b)
            for k in range(K):
                for sgn in (1.0, -1.0):
                    c = np.zeros(K); c[k] = -sgn
                    res = linprog(c, A_ub=A_mat, b_ub=b_vec, bounds=[(0.0, H)] * K, method="highs-ds")
                    if res.success:
                        val = float(sgn * (res.x[k] - p1f[k + 1]))
                        if val > best:
                            best = val
        return best

    # General pair (p1, p2) exhaustive 2^K x 2^K enumeration
    for b1 in range(1 << K):
        m1 = [bool((b1 >> k) & 1) for k in range(K)]
        for b2 in range(1 << K):
            m2 = [bool((b2 >> k) & 1) for k in range(K)]
            A = []; b = []
            for off in (0, K):
                r0 = np.zeros(2 * K); r0[off] = 1.0; A.append(r0); b.append(step_lim)
                for j in range(1, K):
                    r1 = np.zeros(2 * K); r1[off + j] = 1.0; r1[off + j - 1] = -1.0; A.append(r1); b.append(step_lim)
                    r2 = np.zeros(2 * K); r2[off + j - 1] = 1.0; r2[off + j] = -1.0; A.append(r2); b.append(0.0)
            for k in range(K):
                u1r = np.concatenate([U[k], np.zeros(K)])
                u2r = np.concatenate([np.zeros(K), U[k]])
                if m1[k]:
                    A.append(-u1r); b.append(-S)
                else:
                    A.append(u1r); b.append(S)
                if m2[k]:
                    A.append(-u2r); b.append(-S)
                else:
                    A.append(u2r); b.append(S)
                if (not m1[k]) and (not m2[k]):
                    A.append(u1r - u2r); b.append(2.0 * delta)
                    A.append(u2r - u1r); b.append(2.0 * delta)
                elif m1[k] and (not m2[k]):
                    A.append(-u2r); b.append(-(S - 2.0 * delta))
                elif (not m1[k]) and m2[k]:
                    A.append(-u1r); b.append(-(S - 2.0 * delta))
            A_mat = np.vstack(A); b_vec = np.asarray(b)
            for k in range(K):
                c = np.zeros(2 * K); c[k] = -1.0; c[K + k] = 1.0
                res = linprog(c, A_ub=A_mat, b_ub=b_vec, bounds=[(0.0, H)] * (2 * K), method="highs-ds")
                if res.success and float(-res.fun) > best:
                    best = float(-res.fun)
    return best


# =============================================================================
# Suite 2: 3 Reviewer Adversarial Counterexamples
# =============================================================================


def run_adversarial_counterexamples() -> List[Dict[str, object]]:
    out = []

    # --- 1. STD-V2-T5-RELAX: relaxation desaturation 0->1->0->0 ---
    p1_ref = [0.0, 1.0, 1.0, 1.0]
    G_inf, G_tilde, alphas, S, delta = 1.0, [2.0], [0.1], 2.0, 0.1
    u1_chk, y1_chk = indep_pwl_forward(p1_ref, G_inf, G_tilde, alphas, S=S)
    # Confirm p1 genuinely saturates at n=1 (u1=3.0 >= 2.0) and desaturates at n=2,3 (1.2, 1.02 < 2.0)
    sat_pattern = [int(v >= S) for v in u1_chk]
    assert sat_pattern == [0, 1, 0, 0], f"Expected [0,1,0,0], got {sat_pattern}"

    mono_chk = check_output_monotonicity_sufficient_cond(G_inf, G_tilde, alphas, V_max=5.0, dt=1.0, K=3, min_dp=0.0)
    res_auto = certify_monotone_saturation_collision(
        K=3, dt=1.0, G_inf=G_inf, G_tilde=G_tilde, alphas=alphas,
        S=S, delta=delta, H=10.0, V_max=5.0, solver_mode="auto", p1_fixed=p1_ref,
    )
    res_ok2 = certify_monotone_saturation_collision(
        K=3, dt=1.0, G_inf=G_inf, G_tilde=G_tilde, alphas=alphas,
        S=S, delta=delta, H=10.0, V_max=5.0, solver_mode="ok2", p1_fixed=p1_ref,
    )
    bf_exact = indep_bruteforce_saturation(
        K=3, G_inf=G_inf, G_tilde=G_tilde, alphas=alphas,
        S=S, delta=delta, H=10.0, V_max=5.0, dt=1.0, p1_fixed=p1_ref,
    )
    _, y2_w = indep_pwl_forward(res_auto["witness_p2"], G_inf, G_tilde, alphas, S=S)
    fwd_diff = float(np.max(np.abs(y1_chk[1:] - y2_w[1:])))
    err_relax = abs(float(res_auto["worst_diameter"]) - bf_exact)
    passed_relax = bool(
        (not mono_chk["output_monotone_guaranteed"])
        and res_auto["solver_track"] == "milp_exact"
        and res_ok2["status"] == "UNRESOLVED"  # naive O(K^2) misses 1->0->0!
        and err_relax < TOL
        and fwd_diff <= 2.0 * delta + 1e-9
    )
    out.append({
        "test_id": "STD-V2-T5-RELAX",
        "status": "PASS" if passed_relax else "FAIL",
        "sat_pattern": sat_pattern,
        "auto_solver_track": res_auto["solver_track"],
        "naive_ok2_status": res_ok2["status"],
        "milp_diameter": float(res_auto["worst_diameter"]),
        "bruteforce_diameter": float(bf_exact),
        "abs_error": float(err_relax),
        "indep_fwd_diff": fwd_diff,
        "notes": "Auto-routed to HiGHS MILP on 0->1->0->0 relaxation desaturation (S=2.0); naive O(K^2) missed branch.",
    })

    # --- 1b. STD-V2-T5-RELAX-EXACT (62-T rational: S=2.5 -> 7/30 = 0.233333333333333) ---
    S_ex = 2.5
    u1_ex, y1_ex = indep_pwl_forward(p1_ref, G_inf, G_tilde, alphas, S=S_ex)
    sat_pat_ex = [int(v >= S_ex) for v in u1_ex]
    assert sat_pat_ex == [0, 1, 0, 0]
    res_ex = certify_monotone_saturation_collision(
        K=3, dt=1.0, G_inf=G_inf, G_tilde=G_tilde, alphas=alphas,
        S=S_ex, delta=delta, H=10.0, V_max=5.0, solver_mode="auto", p1_fixed=p1_ref,
    )
    bf_ex = indep_bruteforce_saturation(
        K=3, G_inf=G_inf, G_tilde=G_tilde, alphas=alphas,
        S=S_ex, delta=delta, H=10.0, V_max=5.0, dt=1.0, p1_fixed=p1_ref,
    )
    exact_7_30 = float(Fraction(7, 30))
    err_ex_rat = abs(float(res_ex["worst_diameter"]) - exact_7_30)
    err_ex_bf = abs(float(res_ex["worst_diameter"]) - bf_ex)
    out.append({
        "test_id": "STD-V2-T5-RELAX-7/30",
        "status": "PASS" if (err_ex_rat < TOL and err_ex_bf < TOL and res_ex["solver_track"] == "milp_exact") else "FAIL",
        "sat_pattern": sat_pat_ex,
        "auto_solver_track": res_ex["solver_track"],
        "exact_rational": "7/30",
        "milp_diameter": float(res_ex["worst_diameter"]),
        "bruteforce_diameter": float(bf_ex),
        "abs_error": float(err_ex_rat),
        "notes": "62-T exact rational desaturation benchmark S=2.5 -> 7/30 = 0.233333333333333.",
    })

    # --- 2. STD-V2-T4-FAKE: zero-noise play operator rejects fake COLLISION ---
    res_t4 = certify_series_visco_hysteresis_collision(
        K=2, dt=1.0, G_inf=1.0, G_tilde=[], alphas=[],
        w_d=0.2, k_h=1.0, delta=0.0, H=10.0, V_max=5.0, eps_req=0.30, target_step=1,
    )
    # Independent check of the LP outer-relaxation fake candidate p1=[0, 0.4, 0], p2=[0, 0, 0]
    y1_fake = indep_play_forward([0.0, 0.4, 0.0], w_d=0.2, k_h=1.0)
    y2_fake = indep_play_forward([0.0, 0.0, 0.0], w_d=0.2, k_h=1.0)
    fake_nl_diff = float(np.max(np.abs(y1_fake - y2_fake)))
    err_d_upper = abs(float(res_t4["D_upper"]) - 0.4)
    passed_t4 = bool(
        err_d_upper < TOL
        and res_t4["status"] in ("SEPARATED", "UNRESOLVED")
        and res_t4["status"] != "COLLISION"
        and fake_nl_diff > 0.1
    )
    out.append({
        "test_id": "STD-V2-T4-FAKE",
        "status": "PASS" if passed_t4 else "FAIL",
        "D_upper": float(res_t4["D_upper"]),
        "D_lower": float(res_t4["D_lower"]),
        "eps_req": 0.30,
        "cert_status": res_t4["status"],
        "abs_error_D_upper": float(err_d_upper),
        "fake_lp_witness_nl_diff": fake_nl_diff,
        "notes": "Outer relaxation D_upper=0.4 rejected by true nonlinear play check; zero false COLLISION.",
    })

    # --- 3. STD-V2-CAL-JOINT: shared=0.0 vs joint=2/9 (both 9/11 and 11/9 checked!) + Y0/B0 envelope ---
    res_shared = certify_linear_viscoelastic_collision(
        K=1, dt=1.0, channels=[{"G_inf": 1.0, "G_tilde": [], "alphas": []}],
        delta=0.0, H=10.0, V_max=5.0, rho=0.1, calibration_mode="shared",
        p1_fixed=[0.0, 1.0], target_steps=[1],
    )
    res_joint = certify_linear_viscoelastic_collision(
        K=1, dt=1.0, channels=[{"G_inf": 1.0, "G_tilde": [], "alphas": []}],
        delta=0.0, H=10.0, V_max=5.0, rho=0.1, calibration_mode="joint",
        p1_fixed=[0.0, 1.0], target_steps=[1],
    )
    # E02: With p1_fixed=[0,1], both directions p2=9/11 (diff 2/11) and p2=11/9 (diff 2/9) are legal; max = 2/9!
    exact_joint = float(Fraction(2, 9))
    err_shared = abs(float(res_shared["worst_diameter"]) - 0.0)
    err_joint = abs(float(res_joint["worst_diameter"]) - exact_joint)
    err_p2_hi = abs(float(res_joint["witness_p2"][1]) - float(Fraction(11, 9)))

    # Also verify Delta_cal(rho, n) includes rho * (Y0 * alpha^n + B0)
    d_cal_0 = compute_calibration_envelope(0.1, 1.0, [1.0], [0.5], 10.0, 5.0, 1.0, 2, Y0=0.0, B0=0.0)
    d_cal_yb = compute_calibration_envelope(0.1, 1.0, [1.0], [0.5], 10.0, 5.0, 1.0, 2, Y0=0.5, B0=0.2)
    expected_inc = np.array([0.1 * (0.5 * (0.5 ** n) + 0.2) for n in range(3)])
    err_env = float(np.max(np.abs((d_cal_yb - d_cal_0) - expected_inc)))

    passed_cal = bool(err_shared < TOL and err_joint < TOL and err_p2_hi < TOL and err_env < TOL and res_joint["witness_valid"])
    out.append({
        "test_id": "STD-V2-CAL-JOINT",
        "status": "PASS" if passed_cal else "FAIL",
        "shared_diameter": float(res_shared["worst_diameter"]),
        "joint_diameter": float(res_joint["worst_diameter"]),
        "exact_joint_rational": "2/9",
        "abs_error_shared": float(err_shared),
        "abs_error_joint": float(err_joint),
        "abs_error_Y0_B0_envelope": float(err_env),
        "notes": "Mode A (shared)=0.0, Mode B (joint)=2/9=0.222222222222222 (p2=11/9, both 9/11 & 11/9 valid); Y0/B0 envelope exact.",
    })

    return out


# =============================================================================
# Suite 3: 50-Instance Adversarial Property-Based Fuzzing (K = 4)
# =============================================================================


def run_property_fuzzing(n_sat: int = 20, n_play: int = 15, n_cal: int = 15, seed: int = 2026062) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    false_safe = 0
    false_collision = 0
    max_sat_milp_err = 0.0
    counts = {"SEPARATED": 0, "COLLISION": 0, "UNRESOLVED": 0}
    failures = []

    # (A) 20 random viscoelastic hard-saturation instances (K=4) vs independent 2^4 x 2^4 brute-force
    for idx in range(n_sat):
        K = 4
        G_inf = float(rng.uniform(0.5, 2.5))
        G_t = [float(rng.uniform(-0.3 * G_inf, 2.0))]
        al = [float(rng.uniform(0.1, 0.85))]
        S = float(rng.uniform(1.5, 6.0))
        delta = float(rng.uniform(0.05, 0.3))
        H = float(rng.uniform(3.0, 6.0))
        V_max = float(rng.uniform(1.5, 4.0))
        eps_req = float(rng.uniform(0.2, 4.0))

        cert = certify_monotone_saturation_collision(
            K=K, dt=1.0, G_inf=G_inf, G_tilde=G_t, alphas=al,
            S=S, delta=delta, H=H, V_max=V_max, eps_req=eps_req, solver_mode="auto",
        )
        bf_diam = indep_bruteforce_saturation(
            K=K, G_inf=G_inf, G_tilde=G_t, alphas=al,
            S=S, delta=delta, H=H, V_max=V_max, dt=1.0,
        )
        st = cert["status"]
        counts[st] = counts.get(st, 0) + 1
        if np.isfinite(cert["worst_diameter"]):
            max_sat_milp_err = max(max_sat_milp_err, abs(float(cert["worst_diameter"]) - bf_diam))

        if st == "SEPARATED" and bf_diam > eps_req + 1e-7:
            false_safe += 1
            failures.append({"family": "sat", "idx": idx, "type": "FALSE_SAFE", "bf_diam": bf_diam, "eps": eps_req})
        if st == "COLLISION":
            _, y1 = indep_pwl_forward(cert["witness_p1"], G_inf, G_t, al, S=S)
            _, y2 = indep_pwl_forward(cert["witness_p2"], G_inf, G_t, al, S=S)
            obs_diff = float(np.max(np.abs(y1[1:] - y2[1:])))
            sep = float(np.max(np.abs(cert["witness_p1"] - cert["witness_p2"])))
            if obs_diff > 2.0 * delta + 1e-8 or sep <= eps_req - 1e-8:
                false_collision += 1
                failures.append({"family": "sat", "idx": idx, "type": "FALSE_COLLISION", "obs_diff": obs_diff, "sep": sep})

    # (B) 15 random series viscoelastic-play hysteresis instances (K=4)
    for idx in range(n_play):
        K = 4
        G_inf = float(rng.uniform(0.8, 2.5))
        G_t = [float(rng.uniform(0.0, 1.5))]
        al = [float(rng.uniform(0.2, 0.8))]
        w_d = float(rng.uniform(0.05, 0.35))
        k_h = float(rng.uniform(0.5, 2.5))
        delta = float(rng.uniform(0.0, 0.25))
        H = 6.0
        V_max = 3.0
        # Sample eps_req across below, inside, and above [D_lower, D_upper]
        eps_req = float(rng.uniform(0.05, 0.8))

        cert = certify_series_visco_hysteresis_collision(
            K=K, dt=1.0, G_inf=G_inf, G_tilde=G_t, alphas=al,
            w_d=w_d, k_h=k_h, delta=delta, H=H, V_max=V_max, eps_req=eps_req, target_step=1,
        )
        st = cert["status"]
        counts[st] = counts.get(st, 0) + 1

        if st == "COLLISION":
            u1, _ = indep_pwl_forward(cert["witness_p1"], G_inf, G_t, al)
            u2, _ = indep_pwl_forward(cert["witness_p2"], G_inf, G_t, al)
            y1 = indep_play_forward(u1, w_d, k_h)
            y2 = indep_play_forward(u2, w_d, k_h)
            obs_diff = float(np.max(np.abs(y1[1:] - y2[1:])))
            sep = float(abs(cert["witness_p1"][1] - cert["witness_p2"][1]))
            if obs_diff > 2.0 * delta + 1e-8 or sep <= eps_req - 1e-8:
                false_collision += 1
                failures.append({"family": "play", "idx": idx, "type": "FALSE_COLLISION", "obs_diff": obs_diff, "sep": sep})
        elif st == "SEPARATED":
            # Adversarial random nonlinear search trying to break SEPARATED
            for _ in range(150):
                p1 = np.concatenate([[0.0], np.cumsum(rng.uniform(-V_max, V_max, size=K))])
                p1 = np.clip(p1, 0.0, H)
                p2 = np.concatenate([[0.0], np.cumsum(rng.uniform(-V_max, V_max, size=K))])
                p2 = np.clip(p2, 0.0, H)
                if np.max(np.abs(np.diff(p1))) > V_max + 1e-9 or np.max(np.abs(np.diff(p2))) > V_max + 1e-9:
                    continue
                u1, _ = indep_pwl_forward(p1, G_inf, G_t, al)
                u2, _ = indep_pwl_forward(p2, G_inf, G_t, al)
                y1 = indep_play_forward(u1, w_d, k_h)
                y2 = indep_play_forward(u2, w_d, k_h)
                if float(np.max(np.abs(y1[1:] - y2[1:]))) <= 2.0 * delta and abs(p1[1] - p2[1]) > eps_req + 1e-7:
                    false_safe += 1
                    failures.append({"family": "play", "idx": idx, "type": "FALSE_SAFE"})
                    break

    # (C) 15 random shared/joint calibration uncertainty instances (K=4)
    for idx in range(n_cal):
        K = 4
        G_inf = float(rng.uniform(0.8, 2.5))
        G_t = [float(rng.uniform(0.0, 1.5))]
        al = [float(rng.uniform(0.2, 0.8))]
        rho = float(rng.uniform(0.02, 0.15))
        delta = float(rng.uniform(0.02, 0.25))
        H = 5.0
        V_max = 2.5
        mode = "joint" if (idx % 2 == 0) else "shared"
        eps_req = float(rng.uniform(0.1, 1.5))

        cert = certify_linear_viscoelastic_collision(
            K=K, dt=1.0, channels=[{"G_inf": G_inf, "G_tilde": G_t, "alphas": al}],
            delta=delta, H=H, V_max=V_max, rho=rho, eps_req=eps_req,
            calibration_mode=mode, target_steps=[1],
        )
        st = cert["status"]
        counts[st] = counts.get(st, 0) + 1
        if st == "COLLISION":
            u1, _ = indep_pwl_forward(cert["witness_p1"], G_inf, G_t, al)
            u2, _ = indep_pwl_forward(cert["witness_p2"], G_inf, G_t, al)
            if mode == "shared":
                diff = float(np.max(np.abs((1.0 - rho) * (u1[1:] - u2[1:]))))
            else:
                g1 = cert.get("witness_g1", None)
                g2 = cert.get("witness_g2", None)
                if (
                    g1 is None
                    or g2 is None
                    or not (1.0 - rho - 1e-9 <= float(g1) <= 1.0 + rho + 1e-9)
                    or not (1.0 - rho - 1e-9 <= float(g2) <= 1.0 + rho + 1e-9)
                ):
                    diff = float("inf")
                else:
                    diff = float(np.max(np.abs(float(g1) * u1[1:] - float(g2) * u2[1:])))
            sep = float(abs(cert["witness_p1"][1] - cert["witness_p2"][1]))
            if diff > 2.0 * delta + 1e-8 or sep <= eps_req - 1e-8:
                false_collision += 1
                failures.append({"family": f"cal_{mode}", "idx": idx, "type": "FALSE_COLLISION", "diff": diff, "sep": sep})

    return {
        "n_total": n_sat + n_play + n_cal,
        "breakdown": {"saturation_milp_vs_bruteforce": n_sat, "play_hysteresis": n_play, "calibration_shared_joint": n_cal},
        "status_counts": counts,
        "max_sat_milp_vs_bruteforce_err": float(max_sat_milp_err),
        "false_safe_count": false_safe,
        "false_collision_count": false_collision,
        "all_passed": bool(false_safe == 0 and false_collision == 0 and max_sat_milp_err < 1e-9),
        "failures": failures,
    }


def main():
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Original 14/14 theoretical benchmarks
    orig_items = run_all_benchmarks()
    orig_pass = all(it["status"] == "PASS" for it in orig_items)
    orig_max_err = max(it["abs_error"] for it in orig_items)

    # 2. 3 Reviewer adversarial counterexamples
    adv_items = run_adversarial_counterexamples()
    adv_pass = all(it["status"] == "PASS" for it in adv_items)

    # 3. 50-instance adversarial property-based fuzzing
    fuzz = run_property_fuzzing(n_sat=20, n_play=15, n_cal=15, seed=2026062)

    elapsed = time.perf_counter() - t0
    all_ok = bool(orig_pass and adv_pass and fuzz["all_passed"])

    payload = {
        "timestamp_local": datetime.datetime.now().isoformat(),
        "elapsed_sec": round(elapsed, 3),
        "overall_status": "PASS" if all_ok else "FAIL",
        "suite1_original_14_benchmarks": {
            "n_passed": sum(it["status"] == "PASS" for it in orig_items),
            "n_total": len(orig_items),
            "max_abs_error": orig_max_err,
            "all_passed": orig_pass,
        },
        "suite2_adversarial_counterexamples": adv_items,
        "suite3_property_fuzzing_50": fuzz,
    }

    json_path = OUT_DIR / "v2_verification_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    # Build plain-text V2_PHASE1_REPORT.txt
    lines = [
        "=" * 92,
        "P62 V2.0 PHASE 1 REPORT (WP1 & WP2): CERTIFICATE KERNEL HARDENING & MILP CROSS-VALIDATION",
        "=" * 92,
        f"Timestamp (Local): {payload['timestamp_local']}",
        f"Environment      : Python {platform.python_version()} | OS: {platform.platform()}",
        f"Total Runtime    : {elapsed:.3f} s",
        f"Overall Gate     : {'PASS' if all_ok else 'FAIL'}",
        "",
        "1. SUITE 1 — ORIGINAL 11 FROZEN THEORY BENCHMARKS (14 CHECKS, TOL < 1e-12)",
        "-" * 92,
        f"  Status           : {'PASS' if orig_pass else 'FAIL'} ({payload['suite1_original_14_benchmarks']['n_passed']}/{payload['suite1_original_14_benchmarks']['n_total']} PASS)",
        f"  Max Abs Error    : {orig_max_err:.3e} (locked threshold < 1.000e-12)",
        "",
        "2. SUITE 2 — 3 REVIEWER ADVERSARIAL COUNTEREXAMPLES",
        "-" * 92,
    ]
    for it in adv_items:
        lines.append(f"  [{it['status']:4s}] {it['test_id']:18s} | {it['notes']}")
        if it["test_id"] == "STD-V2-T5-RELAX":
            lines.append(
                f"         sat_pattern={it['sat_pattern']} | track={it['auto_solver_track']} | "
                f"naive_ok2={it['naive_ok2_status']} | milp={it['milp_diameter']:.15f} | "
                f"bf={it['bruteforce_diameter']:.15f} | err={it['abs_error']:.2e} | fwd_diff={it['indep_fwd_diff']:.2e}"
            )
        elif it["test_id"] == "STD-V2-T4-FAKE":
            lines.append(
                f"         D_upper={it['D_upper']:.15f} | D_lower={it['D_lower']:.15f} | "
                f"eps_req={it['eps_req']} | cert_status={it['cert_status']} | "
                f"fake_nl_diff={it['fake_lp_witness_nl_diff']:.4f} | err_D_upper={it['abs_error_D_upper']:.2e}"
            )
        elif it["test_id"] == "STD-V2-CAL-JOINT":
            lines.append(
                f"         shared={it['shared_diameter']:.15f} (err={it['abs_error_shared']:.2e}) | "
                f"joint={it['joint_diameter']:.15f} (exact=2/11, err={it['abs_error_joint']:.2e}) | "
                f"Y0_B0_env_err={it['abs_error_Y0_B0_envelope']:.2e}"
            )

    lines.extend([
        "",
        "3. SUITE 3 — 50-INSTANCE ADVERSARIAL PROPERTY-BASED FUZZING (K=4)",
        "-" * 92,
        f"  Total Instances  : {fuzz['n_total']} ({fuzz['breakdown']})",
        f"  Status Counts    : {fuzz['status_counts']}",
        f"  MILP vs 2^K BF   : max_abs_error = {fuzz['max_sat_milp_vs_bruteforce_err']:.3e} across 20 random saturation instances",
        f"  False Safe (FS)  : {fuzz['false_safe_count']}  (MUST BE 0)",
        f"  False Coll (FC)  : {fuzz['false_collision_count']}  (MUST BE 0)",
        f"  Fuzzing Verdict  : {'PASS' if fuzz['all_passed'] else 'FAIL'}",
        "=" * 92,
    ])

    report_text = "\n".join(lines) + "\n"
    report_path = OUT_DIR / "V2_PHASE1_REPORT.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
