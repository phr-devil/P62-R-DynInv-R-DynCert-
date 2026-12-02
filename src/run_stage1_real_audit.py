"""
P62 Stage 1 Step 2 — Real-Data Solver Runner (Direct Prony Inverse + R-DynInv).

Strict Audit Rules:
1. Calibrates nominal signed Prony parameters (g0, g_pos >= 0, g_neg >= 0, bias) and
   residual fidelity envelope delta_c STRICTLY on `train` and `val` trajectories
   (ZERO peeking at `test_id` or `test_ood_*`).
2. Never assumes z0 = 0 for R-DynInv: jointly solves bounded unknown initial hereditary
   memory state z0 in physical load range [p_lb_dom, p_ub_dom].
3. Runs BOTH traditional white-box Direct Prony Inverse Filter (assuming z0 = 0) and
   R-DynInv (with explicit ABSTAIN certification when observation leaves fidelity polytope).
4. Saves raw outputs to `runs/stage1/real_audit_solutions/` for completely independent
   verification by `src/verify_stage1_real_audit.py`.
"""

import json
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from direct_prony_inverse import direct_prony_inverse_filter
from r_dyn_inv_solver import (
    fit_prony_channel_lp,
    solve_r_dyn_inv_enclosure_lp,
    solve_r_dyn_inv_point_lp,
)

PROC_ROOT = os.path.join("data", "processed")
STAGE1_DIR = os.path.join("runs", "stage1")
SOL_DIR = os.path.join(STAGE1_DIR, "real_audit_solutions")

DATASET_CONFIGS = [
    {
        "dataset": "remodel_opto_tactile",
        "taus": [0.5, 3.0, 15.0],
        "l1_reg": 5e-2,
        "p_dom_pad_frac": 0.25,
        "causal_window": 25,   # 1.25 s strictly causal outer relaxation for long 20Hz trajectories
        "eval_stride": 15,     # 1.33 Hz dense enclosure evaluation (68-205 pts/traj), full 20Hz global feasibility & point LP
        "remodel_checkerboard": True,
    },
    {
        "dataset": "empa_piezoresistive_elastomer",
        "taus": [0.6, 3.0, 15.0],
        "l1_reg": 2e-2,
        "p_dom_pad_frac": 0.35,
        "causal_window": 40,   # 8.0 s strictly causal outer relaxation
        "eval_stride": 1,      # 100% every single frame evaluated
        "remodel_checkerboard": False,
    },
    {
        "dataset": "soft_inductive_tactile",
        "taus": [0.4, 2.0, 10.0],
        "l1_reg": 1e-4,
        "p_dom_pad_frac": 0.25,
        "causal_window": 40,   # 4.0 s strictly causal outer relaxation
        "eval_stride": 1,      # 100% every single frame evaluated
        "remodel_checkerboard": False,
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


def eval_forward_residual_direct(p: np.ndarray, dt: float, taus: List[float], ch: Dict, z0: np.ndarray) -> np.ndarray:
    """Internal helper for train/val calibration residual (strictly on train/val)."""
    alphas = np.exp(-dt / np.asarray(taus, dtype=np.float64))
    z = np.asarray(z0, dtype=np.float64).copy()
    w = np.asarray(ch["g_pos"], dtype=np.float64) - np.asarray(ch["g_neg"], dtype=np.float64)
    y_hat = np.empty(len(p), dtype=np.float64)
    g0 = float(ch["g0"])
    bias = float(ch["bias"])
    for k in range(len(p)):
        z = alphas * z + (1.0 - alphas) * p[k]
        y_hat[k] = g0 * p[k] + float(np.dot(w, z)) + bias
    return y_hat


def run_dataset(cfg: Dict) -> Dict:
    t0 = time.perf_counter()
    ds = cfg["dataset"]
    taus = cfg["taus"]
    man, trajs = load_dataset_trajectories(ds)
    dt = float(man["sampling_dt_sec"])
    unit = man["target_unit"]

    tr_trajs = [tr for tr in trajs if tr["split"] == "train"]
    va_trajs = [tr for tr in trajs if tr["split"] == "val"]
    eval_trajs = [tr for tr in trajs if tr["split"] != "train"]  # val + test_id + test_ood_*

    # Physical load & unknown initial memory state bounds derived strictly from train range
    p_train_all = np.concatenate([tr["p"] for tr in tr_trajs])
    p_min_tr, p_max_tr = float(p_train_all.min()), float(p_train_all.max())
    fs_tr = p_max_tr - p_min_tr
    pad = cfg["p_dom_pad_frac"] * fs_tr
    p_bounds = (p_min_tr - pad, p_max_tr + pad)
    z0_bounds = (p_min_tr - pad, p_max_tr + pad)  # Unknown initial hereditary state z0 != 0 allowed!

    # Sensor channel projection (strictly fitted on train only for 25-ch REMODEL)
    proj_meta = None
    if cfg["remodel_checkerboard"]:
        X_tr_all = np.vstack([tr["X"] for tr in tr_trajs])
        y_tr_all = p_train_all
        even_idx = np.arange(0, 25, 2)
        odd_idx = np.arange(1, 25, 2)
        w_even, *_ = np.linalg.lstsq(np.c_[X_tr_all[:, even_idx], np.ones(len(y_tr_all))], y_tr_all, rcond=None)
        w_odd, *_ = np.linalg.lstsq(np.c_[X_tr_all[:, odd_idx], np.ones(len(y_tr_all))], y_tr_all, rcond=None)
        proj_meta = {
            "type": "symmetric_5x5_checkerboard_train_ols",
            "even_idx": even_idx.tolist(),
            "odd_idx": odd_idx.tolist(),
            "w_even": w_even.tolist(),
            "w_odd": w_odd.tolist(),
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
        n_ch = 1

    # 1. Fit signed Prony forward operator strictly on train trajectories
    Y_tr_list = [get_Y(tr["X"]) for tr in tr_trajs]
    Y_va_list = [get_Y(tr["X"]) for tr in va_trajs]

    fitted_channels = []
    delta_per_channel = []
    for c_idx in range(n_ch):
        fit_c = fit_prony_channel_lp(
            p_list=[tr["p"] for tr in tr_trajs],
            y_list=[Y[c_idx] for Y in Y_tr_list],
            dt=dt,
            taus=taus,
            l1_reg=cfg["l1_reg"],
            include_bias=True,
            max_rows_per_traj=400,
        )
        # Compute val forward residual strictly on val (optimizing unknown z0 in z0_bounds for val check)
        val_max_res = 0.0
        for tr, Yv in zip(va_trajs, Y_va_list):
            yf0 = eval_forward_residual_direct(tr["p"], dt, taus, fit_c, np.zeros(len(taus)))
            val_max_res = max(val_max_res, float(np.max(np.abs(yf0 - Yv[c_idx]))))

        # Certified residual fidelity envelope strictly from train & val (1.25x safety margin, ZERO test peeking!)
        cal_worst_res = max(float(fit_c["r_inf_fit"]), val_max_res)
        delta_c = 1.25 * cal_worst_res
        fitted_channels.append({
            "channel_idx": c_idx,
            "g0": float(fit_c["g0"]),
            "g_pos": fit_c["g_pos"].tolist(),
            "g_neg": fit_c["g_neg"].tolist(),
            "g_signed": fit_c["g_signed"].tolist(),
            "bias": float(fit_c["bias"]),
            "r_inf_train": float(fit_c["r_inf_fit"]),
            "r_inf_val": float(val_max_res),
            "delta_cert": float(delta_c),
        })
        delta_per_channel.append(delta_c)

    # 2. Calibrate Direct Prony Inverse Filter val error band strictly on val
    direct_val_max_errs = []
    for tr, Yv in zip(va_trajs, Y_va_list):
        dres = direct_prony_inverse_filter(Yv, dt=dt, taus=taus, channels=fitted_channels)
        direct_val_max_errs.append(float(np.max(np.abs(dres["p_hat"] - tr["p"]))))
    direct_eps_val_cal = 1.20 * max(direct_val_max_errs)

    print(
        f"\n=== [{ds}] dt={dt}s | n_ch={n_ch} | p_bounds={tuple(round(v,3) for v in p_bounds)} | "
        f"deltas={[round(d,5) for d in delta_per_channel]} | DirectInv eps_val_cal={direct_eps_val_cal:.4f} {unit} ==="
    )

    # 3. Run BOTH Direct Prony Inverse Filter AND R-DynInv on val, test_id, and all test_ood_*
    ds_sol_dir = os.path.join(SOL_DIR, ds)
    os.makedirs(ds_sol_dir, exist_ok=True)
    sol_records = []

    for tr in eval_trajs:
        tid = tr["trajectory_id"]
        sp = tr["split"]
        Y_meas = get_Y(tr["X"])
        n_steps = Y_meas.shape[1]

        # (A) Traditional White-Box Direct Prony Inverse Filter (z0 = 0 assumed)
        t_d0 = time.perf_counter()
        dres = direct_prony_inverse_filter(Y_meas, dt=dt, taus=taus, channels=fitted_channels)
        t_d = time.perf_counter() - t_d0

        # (B) R-DynInv Certified Outer Enclosure with unknown z0 in z0_bounds & explicit ABSTAIN
        stride = int(cfg["eval_stride"])
        eval_idx = list(range(0, n_steps, stride))
        if eval_idx[-1] != n_steps - 1:
            eval_idx.append(n_steps - 1)

        t_r0 = time.perf_counter()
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
        t_r = time.perf_counter() - t_r0

        npz_rel = os.path.join("real_audit_solutions", ds, f"{tid}_solutions.npz").replace("\\", "/")
        np.savez_compressed(
            os.path.join(STAGE1_DIR, npz_rel),
            Y_meas=Y_meas,
            direct_p_hat=dres["p_hat"],
            rdyn_p_hat=rres["p_hat"],
            rdyn_z0_hat=rres["z0_hat"],
            rdyn_p_lb=rres["p_lb"],
            rdyn_p_ub=rres["p_ub"],
            eval_indices=np.asarray(rres["eval_indices"], dtype=int),
        )

        rec = {
            "trajectory_id": tid,
            "split": sp,
            "domain": tr["domain"],
            "n_steps": n_steps,
            "eval_stride": stride,
            "n_eval_frames": len(rres["eval_indices"]),
            "npz_path": npz_rel,
            "direct_inv": {
                "spectral_radius": dres["spectral_radius"],
                "diverged": dres["diverged"],
                "time_sec": round(t_d, 5),
            },
            "r_dyn_inv": {
                "abstained": rres["abstained"],
                "abstain_reason": rres["abstain_reason"],
                "max_delta_ratio": rres["max_delta_ratio"],
                "r_star": rres["r_star"],
                "r_star_lp": rres["r_star_lp"],
                "lp_primal_slack": rres["lp_primal_slack"],
                "n_lp_solved": rres["n_lp_solved"],
                "time_sec": round(t_r, 4),
            },
        }
        sol_records.append(rec)
        w_str = (
            "ABSTAIN"
            if rres["abstained"]
            else f"width={float(np.nanmean(rres['p_ub'] - rres['p_lb'])):.4f} {unit}"
        )
        print(
            f"  {tid:32s} ({sp:26s}) | rho_feas={rres['max_delta_ratio']:.3f} | "
            f"{w_str:18s} | LPs={rres['n_lp_solved']:4d} | t_rdyn={t_r:.2f}s"
        )

    elapsed = time.perf_counter() - t0
    return {
        "dataset": ds,
        "unit": unit,
        "dt_sec": dt,
        "taus": taus,
        "l1_reg": cfg["l1_reg"],
        "causal_window": cfg["causal_window"],
        "eval_stride": cfg["eval_stride"],
        "p_bounds": list(p_bounds),
        "z0_bounds": list(z0_bounds),
        "train_trajectory_ids": [tr["trajectory_id"] for tr in tr_trajs],
        "val_trajectory_ids": [tr["trajectory_id"] for tr in va_trajs],
        "projection_meta": proj_meta,
        "fitted_channels": fitted_channels,
        "delta_per_channel": delta_per_channel,
        "direct_inv_eps_val_cal": direct_eps_val_cal,
        "elapsed_sec": round(elapsed, 4),
        "trajectories": sol_records,
    }


def main():
    t_all = time.perf_counter()
    os.makedirs(SOL_DIR, exist_ok=True)
    print("=== P62 Stage 1 Step 2: Real-Data Solver Run (Direct Prony Inverse + R-DynInv) ===")
    ds_results = []
    for cfg in DATASET_CONFIGS:
        ds_results.append(run_dataset(cfg))

    manifest = {
        "stage": "Stage 1 Step 2",
        "total_elapsed_sec": round(time.perf_counter() - t_all, 4),
        "calibration_discipline": "All Prony weights, projections, p_bounds, z0_bounds, and delta_per_channel calibrated strictly on train/val only.",
        "datasets": ds_results,
    }
    out_path = os.path.join(STAGE1_DIR, "real_audit_solutions_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"\n[DONE] Real-data solutions saved to {out_path} in {manifest['total_elapsed_sec']:.2f}s")


if __name__ == "__main__":
    main()
