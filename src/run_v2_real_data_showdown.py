"""
P62 V2.0 Phase 2 (WP3 & WP4) — Unified Exact PWL Boltzmann Online Causal Showdown Runner
with Monotone Hammerstein Nonlinear Calibration for EMPA.

Key V2.0 Upgrades:
1. Unified Discrete Kernel (WP3-A):
   Uses the EXACT piecewise-linear Boltzmann integration kernel
       s_m[n] = alpha_m * s_m[n-1] + G_tilde_m * (p[n] - p[n-1])
   matching all theoretical theorems (eliminating the Stage 1 ZOH discrepancy).
2. Strict Online Causality (WP3-A):
   - ZERO global trajectory-level feasibility pre-peeking.
   - REMODEL 25-ch spatial PCA subspace guard runs strictly PER-FRAME online
     (current frame x[k] orthogonal residual only).
   - Causal sliding window [max(0, k - W + 1), k] retains rate bounds |dp| <= V_max*dt,
     unknown window-entry memory bounds Y0_m, and augmented calibration envelope.
3. Monotone Hammerstein Nonlinear Calibration (WP4):
   - On `empa_piezoresistive_elastomer`, runs BOTH `r_dyn_inv_linear` AND
     `r_dyn_inv_hammerstein` (5-segment strictly monotone PWL static inverse map
     psi^{-1}(y) fitted strictly on train, residual delta_cal calibrated strictly on val).
4. Zero Test Leakage:
   - All Prony weights, Hammerstein knots/slopes, PCA subspace, delta_cal, Y0, and V_max
     are fitted/calibrated STRICTLY on train/val (ZERO peeking at test_id / test_ood_*).
"""

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from r_dyn_inv_solver import (
    apply_monotone_hammerstein_pwl,
    fit_monotone_hammerstein_pwl,
    fit_pwl_prony_channel_lp,
    solve_online_causal_pwl_enclosure,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_ROOT = REPO_ROOT / "data" / "processed"
OUT_DIR = REPO_ROOT / "runs" / "v2_real_data_showdown"
SOL_DIR = OUT_DIR / "solutions"

DATASET_CONFIGS = [
    {
        "dataset": "remodel_opto_tactile",
        "taus": [0.5, 3.0, 15.0],
        "l1_reg": 5e-2,
        "p_dom_pad_frac": 0.25,
        "causal_window": 20,
        "eval_stride": 15,
        "remodel_checkerboard": True,
        "subspace_rank": 6,
        "run_hammerstein": False,
        "tikhonov_lambda": 1e-3,
        "lp_alpha": 0.25,
        "theta_abstain": 0.85,
    },
    {
        "dataset": "empa_piezoresistive_elastomer",
        "taus": [0.6, 3.0, 15.0],
        "l1_reg": 2e-2,
        "p_dom_pad_frac": 0.35,
        "causal_window": 30,
        "eval_stride": 1,
        "remodel_checkerboard": False,
        "subspace_rank": None,
        "run_hammerstein": True,
        "ham_segments": 5,
        "tikhonov_lambda": 1e-2,
        "lp_alpha": 0.30,
        "theta_abstain": 0.85,
    },
    {
        "dataset": "soft_inductive_tactile",
        "taus": [0.4, 2.0, 10.0],
        "l1_reg": 1e-4,
        "p_dom_pad_frac": 0.25,
        "causal_window": 30,
        "eval_stride": 1,
        "remodel_checkerboard": False,
        "subspace_rank": None,
        "run_hammerstein": False,
        "tikhonov_lambda": 1e-3,
        "lp_alpha": 0.25,
        "theta_abstain": 0.85,
    },
]


def load_dataset(ds: str) -> Tuple[Dict, List[Dict]]:
    ds_dir = PROC_ROOT / ds
    with open(ds_dir / "audit_manifest.json", "r", encoding="utf-8") as f:
        man = json.load(f)
    trajs = []
    for meta in man["trajectories"]:
        arr = np.loadtxt(ds_dir / meta["csv_path"], delimiter=",", skiprows=1)
        trajs.append({
            "trajectory_id": meta["trajectory_id"],
            "split": meta["split"],
            "domain": meta["domain"],
            "t": arr[:, 0],
            "p": arr[:, 1],
            "X": arr[:, 2:],
        })
    return man, trajs


def eval_pwl_forward_train_val(p: np.ndarray, ch: Dict) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact PWL Boltzmann forward model on train/val (returns y_hat and max |s_m|)."""
    p_arr = np.asarray(p, dtype=np.float64).reshape(-1)
    gt = np.asarray(ch["G_tilde"], dtype=np.float64)
    al = np.asarray(ch["alphas"], dtype=np.float64)
    M = len(gt)
    s = np.zeros(M, dtype=np.float64)
    max_s = np.zeros(M, dtype=np.float64)
    y = np.zeros(len(p_arr), dtype=np.float64)
    G_inf = float(ch["G_inf"])
    bias = float(ch["bias"])
    y[0] = G_inf * p_arr[0] + bias
    for n in range(1, len(p_arr)):
        dp = p_arr[n] - p_arr[n - 1]
        if M > 0:
            s = al * s + gt * dp
            max_s = np.maximum(max_s, np.abs(s))
        y[n] = G_inf * p_arr[n] + float(np.sum(s)) + bias
    return y, max_s


def regularized_direct_pwl_inverse(
    y_meas: np.ndarray,
    channels: Sequence[Dict],
    tikhonov_lambda: float = 1e-3,
    lp_alpha: float = 0.25,
) -> np.ndarray:
    """
    Baseline 2 (unified PWL kernel): Tikhonov + causal low-pass regularized direct inverse
    for u_c[n] = (G_inf_c + sum G_tilde) * p[n] + sum(alpha*s[n-1] - G_tilde*p[n-1]) + bias.
    """
    Y = np.asarray(y_meas, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch, n_steps = Y.shape
    M = len(channels[0]["G_tilde"])
    g_inst = np.array([float(ch["G_inf"]) + float(np.sum(ch["G_tilde"])) for ch in channels], dtype=np.float64)
    G_mat = np.array([np.asarray(ch["G_tilde"], dtype=np.float64) for ch in channels], dtype=np.float64)
    A_mat = np.array([np.asarray(ch["alphas"], dtype=np.float64) for ch in channels], dtype=np.float64)
    bias = np.array([float(ch["bias"]) for ch in channels], dtype=np.float64)

    denom = float(np.dot(g_inst, g_inst)) + float(tikhonov_lambda)
    s_state = np.zeros((n_ch, M), dtype=np.float64)
    p_inv = np.zeros(n_steps, dtype=np.float64)
    p_prev = 0.0
    for k in range(n_steps):
        if k == 0:
            resid = Y[:, 0] - bias
            g_static = np.array([float(ch["G_inf"]) for ch in channels], dtype=np.float64)
            pk_raw = float(np.dot(g_static, resid) / (float(np.dot(g_static, g_static)) + tikhonov_lambda))
        else:
            mem = np.sum(A_mat * s_state - G_mat * p_prev, axis=1) if M > 0 else 0.0
            resid = Y[:, k] - bias - mem
            pk_raw = float(np.dot(g_inst, resid) / denom)
        pk_raw = float(np.clip(pk_raw, -1e6, 1e6)) if np.isfinite(pk_raw) else 0.0
        pk = pk_raw if k == 0 else (1.0 - lp_alpha) * pk_raw + lp_alpha * p_prev
        p_inv[k] = pk
        if k > 0 and M > 0:
            s_state = A_mat * s_state + G_mat * (pk - p_prev)
        p_prev = pk
    return p_inv


def run_dataset(cfg: Dict) -> Dict:
    t0 = time.perf_counter()
    ds = cfg["dataset"]
    taus = cfg["taus"]
    man, trajs = load_dataset(ds)
    dt = float(man["sampling_dt_sec"])
    unit = man["target_unit"]

    tr_trajs = [tr for tr in trajs if tr["split"] == "train"]
    va_trajs = [tr for tr in trajs if tr["split"] == "val"]
    test_trajs = [tr for tr in trajs if tr["split"] not in ("train", "val")]  # STRICT TEST-ONLY

    p_train_all = np.concatenate([tr["p"] for tr in tr_trajs])
    p_min_tr, p_max_tr = float(p_train_all.min()), float(p_train_all.max())
    fs_tr = p_max_tr - p_min_tr
    pad = cfg["p_dom_pad_frac"] * fs_tr
    p_bounds = (p_min_tr - pad, p_max_tr + pad)

    # Conservative physical slew rate bound V_max (calibrated on train+val with 25x OOD step allowance)
    tv_rates = [float(np.max(np.abs(np.diff(tr["p"]))) / dt) for tr in (tr_trajs + va_trajs)]
    v_max_cal = max(25.0 * max(tv_rates), fs_tr / dt)

    # Spatial projection & online per-frame PCA subspace guard (strictly train/val)
    subspace_guard = None
    if cfg["remodel_checkerboard"]:
        X_tr_all = np.vstack([tr["X"] for tr in tr_trajs])
        even_idx = np.arange(0, 25, 2)
        odd_idx = np.arange(1, 25, 2)
        w_even, *_ = np.linalg.lstsq(np.c_[X_tr_all[:, even_idx], np.ones(len(p_train_all))], p_train_all, rcond=None)
        w_odd, *_ = np.linalg.lstsq(np.c_[X_tr_all[:, odd_idx], np.ones(len(p_train_all))], p_train_all, rcond=None)

        x_mean = X_tr_all.mean(axis=0)
        _, _, Vt = np.linalg.svd(X_tr_all - x_mean, full_matrices=False)
        rank = int(cfg["subspace_rank"])
        V_sub = Vt[:rank, :]
        P_proj = V_sub.T @ V_sub

        def subspace_res_per_frame(X_mat: np.ndarray) -> np.ndarray:
            Xc = X_mat - x_mean
            return np.linalg.norm(Xc - Xc @ P_proj, axis=1)

        tr_sub_max = max(float(np.max(subspace_res_per_frame(tr["X"]))) for tr in tr_trajs)
        va_sub_max = max(float(np.max(subspace_res_per_frame(tr["X"]))) for tr in va_trajs)
        sub_thresh = 1.25 * max(tr_sub_max, va_sub_max)
        subspace_guard = {"rank": rank, "train_max": tr_sub_max, "val_max": va_sub_max, "threshold": sub_thresh}

        def get_Y(X):
            return np.vstack([
                X[:, even_idx] @ w_even[:-1] + w_even[-1],
                X[:, odd_idx] @ w_odd[:-1] + w_odd[-1],
            ])
        n_ch = 2
    else:
        def get_Y(X):
            return X.T.copy()

        def subspace_res_per_frame(X_mat: np.ndarray) -> np.ndarray:
            return np.zeros(len(X_mat), dtype=np.float64)

        sub_thresh = float("inf")
        n_ch = 1

    # Fit exact PWL Boltzmann model strictly on train, calibrate delta_cal & Y0 strictly on val
    def fit_and_calibrate(Y_tr_list, Y_va_list, label: str):
        fitted_chs = []
        deltas = []
        y0_list = []
        for ci in range(n_ch):
            fit_c = fit_pwl_prony_channel_lp(
                p_list=[tr["p"] for tr in tr_trajs],
                y_list=[Y[ci] for Y in Y_tr_list],
                dt=dt, taus=taus, l1_reg=cfg["l1_reg"], include_bias=True, max_rows_per_traj=400,
            )
            ch_dict = {
                "channel_idx": ci,
                "G_inf": float(fit_c["G_inf"]),
                "G_tilde": fit_c["G_tilde"].tolist(),
                "alphas": fit_c["alphas"].tolist(),
                "bias": float(fit_c["bias"]),
                "r_inf_train": float(fit_c["r_inf_fit"]),
            }
            val_max_res = 0.0
            max_s_all = np.zeros(len(taus), dtype=np.float64)
            for tr, Yt in zip(tr_trajs, Y_tr_list):
                _, ms = eval_pwl_forward_train_val(tr["p"], ch_dict)
                max_s_all = np.maximum(max_s_all, ms)
            for tr, Yv in zip(va_trajs, Y_va_list):
                yf, ms = eval_pwl_forward_train_val(tr["p"], ch_dict)
                val_max_res = max(val_max_res, float(np.max(np.abs(yf - Yv[ci]))))
                max_s_all = np.maximum(max_s_all, ms)

            cal_worst = max(float(fit_c["r_inf_fit"]), val_max_res)
            delta_c = 1.25 * cal_worst
            # Calibrate unknown window-entry state bound Y0_m strictly from train/val max |s_m| (1.25x safety margin)
            y0_c = [1.25 * float(max_s_all[m]) for m in range(len(taus))]
            ch_dict["r_inf_val"] = float(val_max_res)
            ch_dict["delta_cal"] = float(delta_c)
            ch_dict["y0_bound"] = y0_c
            fitted_chs.append(ch_dict)
            deltas.append(delta_c)
            y0_list.append(y0_c)
        print(
            f"  [{ds} | {label}] delta_cal={[round(d, 5) for d in deltas]} | "
            f"G_inf={[round(c['G_inf'], 4) for c in fitted_chs]}"
        )
        return fitted_chs, deltas, y0_list

    Y_tr_raw = [get_Y(tr["X"]) for tr in tr_trajs]
    Y_va_raw = [get_Y(tr["X"]) for tr in va_trajs]
    lin_chs, lin_deltas, lin_y0 = fit_and_calibrate(Y_tr_raw, Y_va_raw, "linear_pwl")

    # Calibrate Regularized Direct PWL Inverse tube strictly on val
    d_val_errs = []
    for tr, Yv in zip(va_trajs, Y_va_raw):
        ph = regularized_direct_pwl_inverse(Yv, lin_chs, cfg["tikhonov_lambda"], cfg["lp_alpha"])
        d_val_errs.append(float(np.max(np.abs(ph - tr["p"]))))
    direct_eps_val = 1.20 * max(d_val_errs)

    # WP4: Monotone Hammerstein PWL front-end (strictly fitted on train only!)
    ham_model = None
    ham_chs = ham_deltas = ham_y0 = None
    if cfg.get("run_hammerstein", False):
        ham_model = fit_monotone_hammerstein_pwl(
            p_list=[tr["p"] for tr in tr_trajs],
            y_list=[Y[0] for Y in Y_tr_raw],
            n_segments=int(cfg.get("ham_segments", 5)),
            min_slope=1e-3,
        )
        Y_tr_ham = [apply_monotone_hammerstein_pwl(Y[0], ham_model)[None, :] for Y in Y_tr_raw]
        Y_va_ham = [apply_monotone_hammerstein_pwl(Y[0], ham_model)[None, :] for Y in Y_va_raw]
        ham_chs, ham_deltas, ham_y0 = fit_and_calibrate(Y_tr_ham, Y_va_ham, "hammerstein_pwl")

    ds_sol_dir = SOL_DIR / ds
    ds_sol_dir.mkdir(parents=True, exist_ok=True)
    sol_records = []

    print(f"\n=== [{ds}] Running STRICT ONLINE CAUSAL evaluation on {len(test_trajs)} TEST-ONLY trajectories ===")
    for tr in test_trajs:
        tid = tr["trajectory_id"]
        sp = tr["split"]
        Y_meas = get_Y(tr["X"])
        n_steps = Y_meas.shape[1]

        stride = int(cfg["eval_stride"])
        eval_idx = list(range(0, n_steps, stride))
        if eval_idx[-1] != n_steps - 1:
            eval_idx.append(n_steps - 1)

        # Online per-frame spatial subspace guard (strictly current frame X[k]!)
        sub_res = subspace_res_per_frame(tr["X"])
        frame_sub_abst = (sub_res > sub_thresh)

        # Baseline 2: Regularized Direct PWL Inverse
        d_phat = regularized_direct_pwl_inverse(Y_meas, lin_chs, cfg["tikhonov_lambda"], cfg["lp_alpha"])

        # Linear R-DynInv (Unified Exact PWL Boltzmann, strictly online causal)
        t_r0 = time.perf_counter()
        lin_res = solve_online_causal_pwl_enclosure(
            y_meas=Y_meas, dt=dt, channels=lin_chs, delta_per_channel=lin_deltas,
            p_bounds=p_bounds, v_max=v_max_cal, y0_per_channel=lin_y0,
            causal_window=cfg["causal_window"], eval_indices=eval_idx,
            theta_abstain=cfg["theta_abstain"], full_scale=fs_tr,
            frame_subspace_abstain=frame_sub_abst,
        )
        t_lin = time.perf_counter() - t_r0

        npz_dict = {
            "eval_indices": np.asarray(eval_idx, dtype=int),
            "direct_p_hat": d_phat,
            "lin_p_lb": lin_res["p_lb"],
            "lin_p_ub": lin_res["p_ub"],
            "lin_p_mid": lin_res["p_mid"],
            "lin_abstain_code": lin_res["abstain_code"],
        }

        ham_info = None
        if ham_model is not None:
            Y_ham = apply_monotone_hammerstein_pwl(Y_meas[0], ham_model)[None, :]
            t_h0 = time.perf_counter()
            ham_res = solve_online_causal_pwl_enclosure(
                y_meas=Y_ham, dt=dt, channels=ham_chs, delta_per_channel=ham_deltas,
                p_bounds=p_bounds, v_max=v_max_cal, y0_per_channel=ham_y0,
                causal_window=cfg["causal_window"], eval_indices=eval_idx,
                theta_abstain=cfg["theta_abstain"], full_scale=fs_tr,
            )
            t_ham = time.perf_counter() - t_h0
            npz_dict["ham_p_lb"] = ham_res["p_lb"]
            npz_dict["ham_p_ub"] = ham_res["p_ub"]
            npz_dict["ham_p_mid"] = ham_res["p_mid"]
            npz_dict["ham_abstain_code"] = ham_res["abstain_code"]
            h_codes = ham_res["abstain_code"][eval_idx]
            h_valid = (h_codes == 0)
            h_w = float(np.mean(ham_res["p_ub"][eval_idx][h_valid] - ham_res["p_lb"][eval_idx][h_valid])) if np.any(h_valid) else float("nan")
            ham_info = {
                "frame_abstain_pct": round(100.0 * float(np.mean(h_codes != 0)), 2),
                "mean_valid_width": None if not np.isfinite(h_w) else round(h_w, 5),
                "time_sec": round(t_ham, 3),
            }

        npz_rel = f"solutions/{ds}/{tid}_v2.npz"
        np.savez_compressed(OUT_DIR / npz_rel, **npz_dict)

        l_codes = lin_res["abstain_code"][eval_idx]
        l_valid = (l_codes == 0)
        l_w = float(np.mean(lin_res["p_ub"][eval_idx][l_valid] - lin_res["p_lb"][eval_idx][l_valid])) if np.any(l_valid) else float("nan")
        rec = {
            "trajectory_id": tid,
            "split": sp,
            "domain": tr["domain"],
            "n_steps": n_steps,
            "eval_stride": stride,
            "n_eval_frames": len(eval_idx),
            "npz_path": npz_rel,
            "lin_frame_abstain_pct": round(100.0 * float(np.mean(l_codes != 0)), 2),
            "lin_mean_valid_width": None if not np.isfinite(l_w) else round(l_w, 5),
            "lin_time_sec": round(t_lin, 3),
            "ham_info": ham_info,
        }
        sol_records.append(rec)
        h_str = f" | HAM: abst={ham_info['frame_abstain_pct']:5.1f}%, w={ham_info['mean_valid_width']}" if ham_info else ""
        print(
            f"  {tid:32s} ({sp:26s}) | LIN: abst={rec['lin_frame_abstain_pct']:5.1f}%, "
            f"w={str(rec['lin_mean_valid_width']):7s}{h_str}"
        )

    return {
        "dataset": ds,
        "unit": unit,
        "dt_sec": dt,
        "fs_train": fs_tr,
        "taus": taus,
        "eval_stride": int(cfg["eval_stride"]),
        "causal_window": int(cfg["causal_window"]),
        "theta_abstain": float(cfg["theta_abstain"]),
        "p_bounds": list(p_bounds),
        "v_max_cal": v_max_cal,
        "train_trajectory_ids": [tr["trajectory_id"] for tr in tr_trajs],
        "val_trajectory_ids": [tr["trajectory_id"] for tr in va_trajs],
        "test_trajectory_ids": [tr["trajectory_id"] for tr in test_trajs],
        "subspace_guard": subspace_guard,
        "lin_channels": lin_chs,
        "ham_model": ham_model,
        "ham_channels": ham_chs,
        "direct_eps_val_cal": direct_eps_val,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "trajectories": sol_records,
    }


def main():
    t_all = time.perf_counter()
    # Enforce V2.0 Phase 1 gate before running real data!
    v2_gate = REPO_ROOT / "runs" / "v2_cert_verification" / "v2_verification_results.json"
    if not v2_gate.exists():
        raise RuntimeError("V2 GATE BLOCKED: Run src/verify_v2_certificates.py first!")
    with open(v2_gate, "r", encoding="utf-8") as f:
        g = json.load(f)
    if g.get("overall_status") != "PASS":
        raise RuntimeError(f"V2 GATE BLOCKED: overall_status={g.get('overall_status')}")

    SOL_DIR.mkdir(parents=True, exist_ok=True)
    print("=== P62 V2.0 Phase 2 (WP3 & WP4): Unified PWL Online Causal Showdown ===")
    ds_results = [run_dataset(cfg) for cfg in DATASET_CONFIGS]
    manifest = {
        "stage": "P62 V2.0 Phase 2 (WP3 & WP4)",
        "total_elapsed_sec": round(time.perf_counter() - t_all, 3),
        "datasets": ds_results,
    }
    out_path = OUT_DIR / "v2_solutions_manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Saved V2.0 showdown solutions to {out_path} in {manifest['total_elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
