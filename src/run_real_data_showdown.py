"""
P62 Phase II Step 3 — Real-Data Three-Way Showdown Runner.

Strict Zero-Leakage & Audit Discipline:
1. Identifies multi-mode signed Prony parameters (positive relaxation + negative reverse-creep)
   STRICTLY on `train` trajectories, enforcing static & instantaneous positive-definiteness.
2. Calibrates conservative observation noise envelope `delta_cal`, initial memory bound `Y0`,
   multi-channel spatial subspace guard (for 25-ch REMODEL), and Tikhonov direct-inverse
   tube radius STRICTLY on `val` trajectories (ZERO peeking at `test_id` or `test_ood_*`).
3. Runs:
   - Baseline 2: Tikhonov / low-pass regularized multi-mode Prony direct inverse filter
   - Ours: R-DynInv certified set inversion (strict [p_lb, p_ub], midpoint estimate,
     polytope-infeasibility ABSTAIN + frame-level width ABSTAIN + spatial subspace guard)
4. Saves raw outputs to `runs/phase2_algo_and_showdown/solutions/` for physically isolated
   verification and three-way aggregation (with frozen Stage 0 LSTM & 1D-CNN) by
   `src/verify_real_data_showdown.py`.
"""

import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from r_dyn_inv_solver import (
    fit_prony_channel_lp,
    solve_r_dyn_inv_enclosure_lp,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_ROOT = str(REPO_ROOT / "data" / "processed")
OUT_DIR = str(REPO_ROOT / "runs" / "phase2_algo_and_showdown")
SOL_DIR = os.path.join(OUT_DIR, "solutions")

DATASET_CONFIGS = [
    {
        "dataset": "remodel_opto_tactile",
        "taus": [0.5, 3.0, 15.0],
        "l1_reg": 5e-2,
        "p_dom_pad_frac": 0.25,
        "causal_window": 25,
        "eval_stride": 15,
        "remodel_checkerboard": True,
        "subspace_rank": 6,
        "tikhonov_lambda": 1e-3,
        "lp_alpha": 0.25,
        "theta_abstain": 0.85,
    },
    {
        "dataset": "empa_piezoresistive_elastomer",
        "taus": [0.6, 3.0, 15.0],
        "l1_reg": 2e-2,
        "p_dom_pad_frac": 0.35,
        "causal_window": 40,
        "eval_stride": 1,
        "remodel_checkerboard": False,
        "subspace_rank": None,
        "tikhonov_lambda": 1e-2,
        "lp_alpha": 0.30,
        "theta_abstain": 0.85,
    },
    {
        "dataset": "soft_inductive_tactile",
        "taus": [0.4, 2.0, 10.0],
        "l1_reg": 1e-4,
        "p_dom_pad_frac": 0.25,
        "causal_window": 40,
        "eval_stride": 1,
        "remodel_checkerboard": False,
        "subspace_rank": None,
        "tikhonov_lambda": 1e-3,
        "lp_alpha": 0.25,
        "theta_abstain": 0.85,
    },
]


def load_dataset_trajectories(dataset_name: str) -> Tuple[Dict, List[Dict]]:
    ds_dir = os.path.join(PROC_ROOT, dataset_name)
    with open(os.path.join(ds_dir, "audit_manifest.json"), "r", encoding="utf-8") as f:
        man = json.load(f)
    trajs = []
    for meta in man["trajectories"]:
        arr = np.loadtxt(os.path.join(ds_dir, meta["csv_path"]), delimiter=",", skiprows=1)
        trajs.append({
            "trajectory_id": meta["trajectory_id"],
            "split": meta["split"],
            "domain": meta["domain"],
            "t": arr[:, 0],
            "p": arr[:, 1],
            "X": arr[:, 2:],
        })
    return man, trajs


def eval_forward_train_val(p: np.ndarray, dt: float, taus: Sequence[float], ch: Dict, z0: np.ndarray) -> np.ndarray:
    alphas = np.exp(-dt / np.asarray(taus, dtype=np.float64))
    z = np.asarray(z0, dtype=np.float64).copy()
    w = np.asarray(ch["g_pos"], dtype=np.float64) - np.asarray(ch["g_neg"], dtype=np.float64)
    g0 = float(ch["g0"])
    bias = float(ch["bias"])
    out = np.empty(len(p), dtype=np.float64)
    for k in range(len(p)):
        z = alphas * z + (1.0 - alphas) * p[k]
        out[k] = g0 * p[k] + float(np.dot(w, z)) + bias
    return out


def regularized_direct_prony_inverse(
    y_meas: np.ndarray,
    dt: float,
    taus: Sequence[float],
    channels: Sequence[Dict[str, object]],
    tikhonov_lambda: float = 1e-3,
    lp_alpha: float = 0.25,
) -> Dict[str, object]:
    """
    Baseline 2: Traditional White-Box Direct Prony Inverse Filter with Tikhonov
    regularization and causal first-order low-pass smoothing (assuming z_init = 0).
    """
    Y = np.asarray(y_meas, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n_ch, n_steps = Y.shape
    m_modes = len(taus)
    alphas = np.array([math.exp(-dt / float(tau)) for tau in taus], dtype=np.float64)
    oma = 1.0 - alphas

    g_inst = np.zeros(n_ch, dtype=np.float64)
    W_prev = np.zeros((n_ch, m_modes), dtype=np.float64)
    bias = np.zeros(n_ch, dtype=np.float64)

    for ci, ch in enumerate(channels):
        g0 = float(ch["g0"])
        w = np.asarray(ch["g_pos"], dtype=np.float64) - np.asarray(ch["g_neg"], dtype=np.float64)
        g_inst[ci] = g0 + float(np.dot(w, oma))
        W_prev[ci, :] = w * alphas
        bias[ci] = float(ch.get("bias", 0.0))

    denom = float(np.dot(g_inst, g_inst)) + float(tikhonov_lambda)
    if m_modes > 0:
        fb_row = (g_inst @ W_prev) / denom
        F_mat = np.diag(alphas) - np.outer(oma, fb_row)
        spectral_radius = float(np.max(np.abs(np.linalg.eigvals(F_mat))))
    else:
        spectral_radius = 0.0

    z = np.zeros(m_modes, dtype=np.float64)
    p_inv = np.zeros(n_steps, dtype=np.float64)
    p_prev = 0.0
    diverged = False
    for k in range(n_steps):
        resid_k = Y[:, k] - bias - (W_prev @ z if m_modes > 0 else 0.0)
        pk_raw = float(np.dot(g_inst, resid_k) / denom)
        if not np.isfinite(pk_raw) or abs(pk_raw) > 1e6:
            diverged = True
            pk_raw = float(np.clip(pk_raw, -1e6, 1e6)) if np.isfinite(pk_raw) else 1e6
        # Causal low-pass smoothing
        pk = pk_raw if k == 0 else (1.0 - lp_alpha) * pk_raw + lp_alpha * p_prev
        p_inv[k] = pk
        p_prev = pk
        if m_modes > 0:
            z = alphas * z + oma * pk

    return {
        "p_hat": p_inv,
        "spectral_radius": spectral_radius,
        "diverged": diverged,
        "tikhonov_lambda": float(tikhonov_lambda),
        "lp_alpha": float(lp_alpha),
    }


def check_channel_positivity(ch: Dict, dt: float, taus: Sequence[float]) -> Dict[str, object]:
    """Verify static and instantaneous positive-definiteness (allowing signed sensitivity sign)."""
    g0 = float(ch["g0"])
    w = np.asarray(ch["g_pos"], dtype=np.float64) - np.asarray(ch["g_neg"], dtype=np.float64)
    alphas = np.exp(-dt / np.asarray(taus, dtype=np.float64))
    g_static = g0 + float(np.sum(w))
    g_inst = g0 + float(np.dot(w, 1.0 - alphas))
    # Enforce same-sign non-degeneracy: |g_static| > 0 and |g_inst| > 0 and g_static * g_inst > 0
    valid = (abs(g_static) > 1e-8) and (abs(g_inst) > 1e-8) and (g_static * g_inst > 0.0)
    return {
        "g_static": g_static,
        "g_inst": g_inst,
        "sign_consistent_positive_definite": bool(valid),
    }


def run_dataset(cfg: Dict) -> Dict:
    t0 = time.perf_counter()
    ds = cfg["dataset"]
    taus = cfg["taus"]
    man, trajs = load_dataset_trajectories(ds)
    dt = float(man["sampling_dt_sec"])
    unit = man["target_unit"]

    tr_trajs = [tr for tr in trajs if tr["split"] == "train"]
    va_trajs = [tr for tr in trajs if tr["split"] == "val"]
    eval_trajs = [tr for tr in trajs if tr["split"] != "train"]

    p_train_all = np.concatenate([tr["p"] for tr in tr_trajs])
    p_min_tr, p_max_tr = float(p_train_all.min()), float(p_train_all.max())
    fs_tr = p_max_tr - p_min_tr
    pad = cfg["p_dom_pad_frac"] * fs_tr
    p_bounds = (p_min_tr - pad, p_max_tr + pad)

    # Calibrate initial memory bound Y0 strictly from train/val load envelope
    p_val_all = np.concatenate([tr["p"] for tr in va_trajs])
    y0_lo = min(p_min_tr, float(p_val_all.min())) - pad
    y0_hi = max(p_max_tr, float(p_val_all.max())) + pad
    z0_bounds = (y0_lo, y0_hi)

    # Spatial projection & multi-channel spatial subspace guard (strictly train/val!)
    proj_meta = None
    subspace_guard = None
    if cfg["remodel_checkerboard"]:
        X_tr_all = np.vstack([tr["X"] for tr in tr_trajs])
        even_idx = np.arange(0, 25, 2)
        odd_idx = np.arange(1, 25, 2)
        w_even, *_ = np.linalg.lstsq(np.c_[X_tr_all[:, even_idx], np.ones(len(p_train_all))], p_train_all, rcond=None)
        w_odd, *_ = np.linalg.lstsq(np.c_[X_tr_all[:, odd_idx], np.ones(len(p_train_all))], p_train_all, rcond=None)
        proj_meta = {
            "type": "symmetric_5x5_checkerboard_train_ols",
            "even_idx": even_idx.tolist(),
            "odd_idx": odd_idx.tolist(),
            "w_even": w_even.tolist(),
            "w_odd": w_odd.tolist(),
        }

        # Fit 25-ch spatial PCA subspace strictly on train, calibrate residual threshold strictly on val
        x_mean = X_tr_all.mean(axis=0)
        Xc_tr = X_tr_all - x_mean
        _, _, Vt = np.linalg.svd(Xc_tr, full_matrices=False)
        rank = int(cfg["subspace_rank"])
        V_sub = Vt[:rank, :]  # (rank, 25)
        P_proj = V_sub.T @ V_sub

        def subspace_res_norm(X_mat: np.ndarray) -> np.ndarray:
            Xc = X_mat - x_mean
            recon = Xc @ P_proj
            return np.linalg.norm(Xc - recon, axis=1)

        val_sub_max = max(float(np.max(subspace_res_norm(tr["X"]))) for tr in va_trajs)
        tr_sub_max = max(float(np.max(subspace_res_norm(tr["X"]))) for tr in tr_trajs)
        subspace_thresh = 1.25 * max(tr_sub_max, val_sub_max)
        subspace_guard = {
            "enabled": True,
            "rank": rank,
            "train_max_res": tr_sub_max,
            "val_max_res": val_sub_max,
            "threshold": subspace_thresh,
        }

        def get_Y(X):
            return np.vstack([
                X[:, even_idx] @ w_even[:-1] + w_even[-1],
                X[:, odd_idx] @ w_odd[:-1] + w_odd[-1],
            ])
        n_ch = 2
    else:
        def get_Y(X):
            return X.T.copy()

        def subspace_res_norm(X_mat: np.ndarray) -> np.ndarray:
            return np.zeros(len(X_mat), dtype=np.float64)

        subspace_thresh = float("inf")
        n_ch = 1

    # 1. Fit signed Prony parameters STRICTLY on train
    Y_tr_list = [get_Y(tr["X"]) for tr in tr_trajs]
    Y_va_list = [get_Y(tr["X"]) for tr in va_trajs]

    fitted_channels = []
    delta_per_channel = []
    for ci in range(n_ch):
        fit_c = fit_prony_channel_lp(
            p_list=[tr["p"] for tr in tr_trajs],
            y_list=[Y[ci] for Y in Y_tr_list],
            dt=dt,
            taus=taus,
            l1_reg=cfg["l1_reg"],
            include_bias=True,
            max_rows_per_traj=400,
        )
        pos_chk = check_channel_positivity(fit_c, dt, taus)
        assert pos_chk["sign_consistent_positive_definite"], (
            f"Positivity violation on {ds} ch{ci}: {pos_chk}"
        )

        # Calibrate conservative observation noise box delta_cal strictly on val
        val_max_res = 0.0
        for tr, Yv in zip(va_trajs, Y_va_list):
            yf = eval_forward_train_val(tr["p"], dt, taus, fit_c, np.zeros(len(taus)))
            val_max_res = max(val_max_res, float(np.max(np.abs(yf - Yv[ci]))))

        cal_worst = max(float(fit_c["r_inf_fit"]), val_max_res)
        delta_c = 1.25 * cal_worst
        fitted_channels.append({
            "channel_idx": ci,
            "g0": float(fit_c["g0"]),
            "g_pos": fit_c["g_pos"].tolist(),
            "g_neg": fit_c["g_neg"].tolist(),
            "g_signed": fit_c["g_signed"].tolist(),
            "bias": float(fit_c["bias"]),
            "r_inf_train": float(fit_c["r_inf_fit"]),
            "r_inf_val": float(val_max_res),
            "delta_cal": float(delta_c),
            "positivity": pos_chk,
        })
        delta_per_channel.append(delta_c)

    # 2. Calibrate Regularized Direct Prony Inverse Filter val error band strictly on val
    direct_val_errs = []
    for tr, Yv in zip(va_trajs, Y_va_list):
        dres = regularized_direct_prony_inverse(
            Yv, dt=dt, taus=taus, channels=fitted_channels,
            tikhonov_lambda=cfg["tikhonov_lambda"], lp_alpha=cfg["lp_alpha"],
        )
        direct_val_errs.append(float(np.max(np.abs(dres["p_hat"] - tr["p"]))))
    direct_eps_val_cal = 1.20 * max(direct_val_errs)

    print(
        f"\n=== [{ds}] dt={dt}s | n_ch={n_ch} | FS={fs_tr:.3f} {unit} | "
        f"delta_cal={[round(d, 5) for d in delta_per_channel]} | "
        f"RegDirectInv eps_val={direct_eps_val_cal:.4f} {unit} ==="
    )

    ds_sol_dir = os.path.join(SOL_DIR, ds)
    os.makedirs(ds_sol_dir, exist_ok=True)
    sol_records = []

    for tr in eval_trajs:
        tid = tr["trajectory_id"]
        sp = tr["split"]
        Y_meas = get_Y(tr["X"])
        n_steps = Y_meas.shape[1]

        # Baseline 2: Regularized Direct Prony Inverse Filter
        t_d0 = time.perf_counter()
        dres = regularized_direct_prony_inverse(
            Y_meas, dt=dt, taus=taus, channels=fitted_channels,
            tikhonov_lambda=cfg["tikhonov_lambda"], lp_alpha=cfg["lp_alpha"],
        )
        t_d = time.perf_counter() - t_d0

        # Check multi-channel spatial subspace guard (for 25-ch REMODEL)
        sub_res_vec = subspace_res_norm(tr["X"])
        max_sub_res = float(np.max(sub_res_vec))
        subspace_abstain = bool(max_sub_res > subspace_thresh)

        stride = int(cfg["eval_stride"])
        eval_idx = list(range(0, n_steps, stride))
        if eval_idx[-1] != n_steps - 1:
            eval_idx.append(n_steps - 1)

        t_r0 = time.perf_counter()
        if subspace_abstain:
            rres = {
                "abstained": True,
                "abstain_reason": f"Spatial subspace residual guard triggered: max_res={max_sub_res:.4f} > thresh={subspace_thresh:.4f}",
                "max_delta_ratio": float("nan"),
                "p_hat": np.full(n_steps, np.nan, dtype=np.float64),
                "z0_hat": np.zeros(len(taus), dtype=np.float64),
                "r_star": float("nan"),
                "p_lb": np.full(n_steps, np.nan, dtype=np.float64),
                "p_ub": np.full(n_steps, np.nan, dtype=np.float64),
                "eval_indices": eval_idx,
                "n_lp_solved": 0,
            }
            frame_abstain = np.ones(len(eval_idx), dtype=bool)
        else:
            rres = solve_r_dyn_inv_enclosure_lp(
                y_meas=Y_meas,
                dt=dt,
                taus=taus,
                channels=fitted_channels,
                delta_per_channel=delta_per_channel,
                p_bounds=p_bounds,
                z0_bounds=z0_bounds,
                eval_indices=eval_idx,
                allow_abstain=True,
                causal_window=cfg["causal_window"],
            )
            if rres["abstained"]:
                frame_abstain = np.ones(len(eval_idx), dtype=bool)
            else:
                widths = rres["p_ub"][eval_idx] - rres["p_lb"][eval_idx]
                frame_abstain = (widths / fs_tr) > float(cfg["theta_abstain"])
        t_r = time.perf_counter() - t_r0

        npz_rel = os.path.join("solutions", ds, f"{tid}_solutions.npz").replace("\\", "/")
        np.savez_compressed(
            os.path.join(OUT_DIR, npz_rel),
            Y_meas=Y_meas,
            direct_p_hat=dres["p_hat"],
            rdyn_p_hat=rres["p_hat"],
            rdyn_z0_hat=rres["z0_hat"],
            rdyn_p_lb=rres["p_lb"],
            rdyn_p_ub=rres["p_ub"],
            eval_indices=np.asarray(eval_idx, dtype=int),
            frame_abstain=frame_abstain.astype(np.int8),
        )

        rec = {
            "trajectory_id": tid,
            "split": sp,
            "domain": tr["domain"],
            "n_steps": n_steps,
            "eval_stride": stride,
            "n_eval_frames": len(eval_idx),
            "npz_path": npz_rel,
            "direct_inv": {
                "spectral_radius": dres["spectral_radius"],
                "diverged": dres["diverged"],
                "time_sec": round(t_d, 5),
            },
            "r_dyn_inv": {
                "abstained_traj": bool(rres["abstained"]),
                "subspace_abstain": subspace_abstain,
                "max_subspace_res": max_sub_res,
                "abstain_reason": rres["abstain_reason"],
                "max_delta_ratio": None if not np.isfinite(rres["max_delta_ratio"]) else float(rres["max_delta_ratio"]),
                "n_abstain_frames": int(np.sum(frame_abstain)),
                "frame_abstain_frac": float(np.mean(frame_abstain)),
                "n_lp_solved": int(rres["n_lp_solved"]),
                "time_sec": round(t_r, 4),
            },
        }
        sol_records.append(rec)
        tag = "ABSTAIN(sub)" if subspace_abstain else ("ABSTAIN(poly)" if rres["abstained"] else f"w={float(np.nanmean(rres['p_ub'][eval_idx]-rres['p_lb'][eval_idx])):.3f} {unit}")
        print(
            f"  {tid:32s} ({sp:26s}) | {tag:18s} | frame_abst={rec['r_dyn_inv']['frame_abstain_frac']*100:5.1f}% | t={t_r:.2f}s"
        )

    return {
        "dataset": ds,
        "unit": unit,
        "dt_sec": dt,
        "fs_train": fs_tr,
        "taus": taus,
        "theta_abstain": float(cfg["theta_abstain"]),
        "tikhonov_lambda": float(cfg["tikhonov_lambda"]),
        "lp_alpha": float(cfg["lp_alpha"]),
        "p_bounds": list(p_bounds),
        "z0_bounds": list(z0_bounds),
        "train_trajectory_ids": [tr["trajectory_id"] for tr in tr_trajs],
        "val_trajectory_ids": [tr["trajectory_id"] for tr in va_trajs],
        "projection_meta": proj_meta,
        "subspace_guard": subspace_guard,
        "fitted_channels": fitted_channels,
        "delta_per_channel": delta_per_channel,
        "direct_inv_eps_val_cal": direct_eps_val_cal,
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "trajectories": sol_records,
    }


def main():
    t_all = time.perf_counter()
    # Gate enforcement check: refuse to run if master benchmark gate did not pass!
    gate_path = os.path.join(OUT_DIR, "master_benchmark_verification.json")
    if not os.path.exists(gate_path):
        raise RuntimeError("GATE BLOCKED: master_benchmark_verification.json not found! Run verify_master_benchmarks.py first.")
    with open(gate_path, "r", encoding="utf-8") as f:
        gate = json.load(f)
    if not gate.get("all_passed", False) or gate.get("max_abs_error", 1.0) >= 1e-12:
        raise RuntimeError(f"GATE BLOCKED: Master benchmark gate did not pass < 1e-12: {gate}")

    os.makedirs(SOL_DIR, exist_ok=True)
    print("=== P62 Phase II Step 3: Real-Data Three-Way Showdown Solver Run ===")
    ds_results = [run_dataset(cfg) for cfg in DATASET_CONFIGS]
    manifest = {
        "stage": "P62 Phase II Real-Data Showdown",
        "gate_verified": True,
        "gate_max_abs_error": gate["max_abs_error"],
        "total_elapsed_sec": round(time.perf_counter() - t_all, 4),
        "datasets": ds_results,
    }
    out_path = os.path.join(OUT_DIR, "real_data_solutions_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Real-data showdown solutions saved to {out_path} in {manifest['total_elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
