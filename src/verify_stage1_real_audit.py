"""
P62 Stage 1 Step 2 — Physically Isolated Independent 3-Way Real-Data Verifier.

Compares FOUR methods (3 classes) strictly on raw processed CSV ground truth:
  1. Black-Box AI: LSTM (Stage 0 checkpoint + val-calibrated tube)
  2. Black-Box AI: 1D-CNN (Stage 0 checkpoint + val-calibrated tube)
  3. Traditional White-Box: Direct Prony Inverse Filter (z0=0 + val-calibrated tube)
  4. Certified Inversion: R-DynInv (unknown z0 + signed Prony + LP outer enclosure + ABSTAIN)

Strict P62 Audit Iron Laws:
- ZERO imports from r_dyn_inv_solver.py, direct_prony_inverse.py, run_stage1_real_audit.py,
  or train_baseline.py.
- Independently re-verifies zero cross-split trajectory leakage.
- Reports BOTH independent trajectory-level coverage (with exact Clopper-Pearson 95% CI)
  AND frame-level in-band fraction, plus ABSTAIN trigger rate and interval widths.
- Outputs `runs/stage1/real_data_audit.json` and `runs/stage1/real_data_audit_summary.csv`.
"""

import csv
import json
import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from models import build_model
from verify_dyn_inv import (
    summarize_verified_trajectories,
    verify_dyn_inv_trajectory,
)

PROC_ROOT = os.path.join("data", "processed")
STAGE0_CKPT_DIR = os.path.join("runs", "stage0_baseline", "checkpoints")
STAGE1_DIR = os.path.join("runs", "stage1")


def eval_symmetric_tube_trajectory(
    trajectory_id: str,
    p_hat: np.ndarray,
    p_true: np.ndarray,
    eps_radius: float,
    enclosure_tol: float = 1e-9,
) -> Dict[str, object]:
    """Independently evaluate a non-abstaining baseline equipped with symmetric tube +/- eps_radius."""
    ph = np.asarray(p_hat, dtype=np.float64).reshape(-1)
    pt = np.asarray(p_true, dtype=np.float64).reshape(-1)
    abs_err = np.abs(ph - pt)
    p_lb = ph - eps_radius
    p_ub = ph + eps_radius
    viol = np.maximum(0.0, np.maximum(p_lb - pt, pt - p_ub))
    max_viol = float(np.max(viol))
    n_viol = int(np.sum(viol > enclosure_tol))
    n_eval = int(len(pt))
    return {
        "trajectory_id": trajectory_id,
        "n_frames": n_eval,
        "abstained": False,
        "fwd_residual_closure_diff": 0.0,
        "point_max_abs_err": float(np.max(abs_err)),
        "point_rmse": float(np.sqrt(np.mean(abs_err ** 2))),
        "point_mae": float(np.mean(abs_err)),
        "n_eval_frames": n_eval,
        "max_enclosure_violation": max_viol,
        "n_violation_frames": n_viol,
        "frame_in_enclosure_frac": float(np.mean(viol <= enclosure_tol)),
        "traj_covered": int(max_viol <= enclosure_tol),
        "mean_enclosure_width": float(2.0 * eps_radius),
        "max_enclosure_width": float(2.0 * eps_radius),
    }


def eval_ai_model_dataset(ds: str, model_type: str, man: Dict, device: torch.device) -> List[Dict]:
    ds_dir = os.path.join(PROC_ROOT, ds)
    ckpt = torch.load(os.path.join(STAGE0_CKPT_DIR, f"{ds}_{model_type}.pt"), map_location="cpu")

    # Audit split disjointness against manifest
    tr_set = set(ckpt["train_trajectory_ids"])
    va_set = set(ckpt["val_trajectory_ids"])
    assert len(tr_set & va_set) == 0

    feat_names = man["feature_names"]
    target_name = man["target_name"]
    st = ckpt["norm_stats"]
    xm = np.asarray(st["x_mean"], dtype=np.float32)
    xs = np.asarray(st["x_std"], dtype=np.float32)
    ym, ys = float(st["y_mean"]), float(st["y_std"])

    model = build_model(model_type, in_dim=len(feat_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    preds = []
    val_max_errs = []
    with torch.no_grad():
        for meta in man["trajectories"]:
            sp = meta["split"]
            if sp == "train":
                continue
            tid = meta["trajectory_id"]
            assert tid not in tr_set, f"LEAKAGE in {ds}/{model_type}: {tid}"
            df = pd.read_csv(os.path.join(ds_dir, meta["csv_path"]))
            X = (df[feat_names].values.astype(np.float32) - xm) / xs
            y_true = df[target_name].values.astype(np.float64)
            xb = torch.tensor(X, dtype=torch.float32, device=device).unsqueeze(0)
            y_hat = model(xb).squeeze(0).cpu().numpy().astype(np.float64) * ys + ym
            if sp == "val":
                val_max_errs.append(float(np.max(np.abs(y_hat - y_true))))
            preds.append((meta, y_hat, y_true))

    eps_val_cal = 1.20 * max(val_max_errs)
    out = []
    for meta, y_hat, y_true in preds:
        rec = eval_symmetric_tube_trajectory(meta["trajectory_id"], y_hat, y_true, eps_val_cal)
        rec["dataset"] = ds
        rec["method"] = model_type
        rec["split"] = meta["split"]
        rec["domain"] = meta["domain"]
        rec["unit"] = man["target_unit"]
        rec["eps_val_cal"] = eps_val_cal
        out.append(rec)
    return out


def main():
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P62 Stage 1 Step 2: Independent 3-Way Real-Data Audit (device={device}) ===")

    with open(os.path.join(STAGE1_DIR, "real_audit_solutions_manifest.json"), "r", encoding="utf-8") as f:
        sol_man = json.load(f)

    all_summary_rows = []
    all_per_traj = []
    leakage_audits = {}

    for ds_entry in sol_man["datasets"]:
        ds = ds_entry["dataset"]
        unit = ds_entry["unit"]
        dt = float(ds_entry["dt_sec"])
        taus = ds_entry["taus"]
        channels = ds_entry["fitted_channels"]

        ds_dir = os.path.join(PROC_ROOT, ds)
        with open(os.path.join(ds_dir, "audit_manifest.json"), "r", encoding="utf-8") as f:
            man = json.load(f)

        # Audit split disjointness
        tr_ids = set(ds_entry["train_trajectory_ids"])
        va_ids = set(ds_entry["val_trajectory_ids"])
        eval_ids = set(t["trajectory_id"] for t in ds_entry["trajectories"] if t["split"] != "val")
        assert len(tr_ids & va_ids) == 0
        assert len(tr_ids & eval_ids) == 0
        assert len(va_ids & eval_ids) == 0
        leakage_audits[ds] = {
            "disjoint_verified": True,
            "n_train": len(tr_ids),
            "n_val": len(va_ids),
            "n_test_total": len(eval_ids),
        }

        meta_by_tid = {m["trajectory_id"]: m for m in man["trajectories"]}

        # 1. Black-Box AI baselines (LSTM, 1D-CNN)
        method_records: Dict[str, List[Dict]] = {
            "lstm": eval_ai_model_dataset(ds, "lstm", man, device),
            "cnn1d": eval_ai_model_dataset(ds, "cnn1d", man, device),
            "direct_prony_inv": [],
            "r_dyn_inv": [],
        }

        # 2. Direct Prony Inverse Filter & R-DynInv (independently audited against raw CSV ground truth)
        direct_val_errs = []
        direct_raw = []
        for trec in ds_entry["trajectories"]:
            tid = trec["trajectory_id"]
            sp = trec["split"]
            meta = meta_by_tid[tid]
            df = pd.read_csv(os.path.join(ds_dir, meta["csv_path"]))
            p_true = df[man["target_name"]].values.astype(np.float64)
            npz = np.load(os.path.join(STAGE1_DIR, trec["npz_path"]))

            # Direct Prony Inverse
            d_phat = npz["direct_p_hat"]
            if sp == "val":
                direct_val_errs.append(float(np.max(np.abs(d_phat - p_true))))
            direct_raw.append((meta, d_phat, p_true, trec["direct_inv"]))

            # R-DynInv independent verification via verify_dyn_inv.py
            r_meta = trec["r_dyn_inv"]
            vrec = verify_dyn_inv_trajectory(
                trajectory_id=tid,
                y_meas=npz["Y_meas"],
                dt=dt,
                taus=taus,
                channels=channels,
                p_hat=npz["rdyn_p_hat"],
                z0_hat=npz["rdyn_z0_hat"],
                solver_r_star=r_meta["r_star"],
                p_lb=npz["rdyn_p_lb"],
                p_ub=npz["rdyn_p_ub"],
                p_true=p_true,
                abstained=r_meta["abstained"],
                enclosure_tol=1e-9,
            )
            vrec["dataset"] = ds
            vrec["method"] = "r_dyn_inv"
            vrec["split"] = sp
            vrec["domain"] = meta["domain"]
            vrec["unit"] = unit
            vrec["max_delta_ratio"] = r_meta["max_delta_ratio"]
            vrec["abstain_reason"] = r_meta["abstain_reason"]
            method_records["r_dyn_inv"].append(vrec)

        # Independently compute val-calibrated tube radius for Direct Prony Inverse
        direct_eps = 1.20 * max(direct_val_errs)
        for meta, d_phat, p_true, dinv_info in direct_raw:
            rec = eval_symmetric_tube_trajectory(meta["trajectory_id"], d_phat, p_true, direct_eps)
            rec["dataset"] = ds
            rec["method"] = "direct_prony_inv"
            rec["split"] = meta["split"]
            rec["domain"] = meta["domain"]
            rec["unit"] = unit
            rec["eps_val_cal"] = direct_eps
            rec["spectral_radius"] = dinv_info["spectral_radius"]
            rec["diverged"] = dinv_info["diverged"]
            method_records["direct_prony_inv"].append(rec)

        print(f"\n==================== {ds} ({unit}) ====================")
        for mname in ["lstm", "cnn1d", "direct_prony_inv", "r_dyn_inv"]:
            recs = method_records[mname]
            all_per_traj.extend(recs)
            groups: Dict[str, List[Dict]] = {}
            for r in recs:
                groups.setdefault(r["split"], []).append(r)
                if r["split"].startswith("test_ood"):
                    groups.setdefault("test_ood_all", []).append(r)
            ordered = (
                ["val", "test_id"]
                + sorted([k for k in groups if k.startswith("test_ood") and k != "test_ood_all"])
                + ["test_ood_all"]
            )
            for sp in ordered:
                if sp not in groups:
                    continue
                s = summarize_verified_trajectories(groups[sp])
                s["dataset"] = ds
                s["method"] = mname
                s["split"] = sp
                s["unit"] = unit
                all_summary_rows.append(s)
                if sp in ("test_id", "test_ood_all") or sp.startswith("test_ood_"):
                    w_str = f"{s['mean_enclosure_width']:.4f}" if s["mean_enclosure_width"] is not None else "N/A(ABST)"
                    fr_str = f"{s['pooled_frame_in_enclosure_pct']:6.2f}%" if s["pooled_frame_in_enclosure_pct"] is not None else "  N/A  "
                    cov_str = f"{s['traj_covered_count']:12s}"
                    ci_str = str(s["traj_coverage_clopper_pearson_95ci"]) if s["traj_coverage_clopper_pearson_95ci"] is not None else "N/A"
                    print(
                        f"  {mname:16s} | {sp:26s} (M={s['n_independent_trajectories']:2d}) | "
                        f"ABST={s['abstain_rate_pct']:5.1f}% | CertCov={cov_str} CP95={ci_str:16s} | "
                        f"Safe={s['safe_nonfalse_count']:5s} ({s['safe_nonfalse_pct']:5.1f}%) | "
                        f"FrameIn={fr_str} | Width={w_str:9s} | PtRMSE={s['mean_traj_point_rmse']:.4f}"
                    )

    elapsed = time.perf_counter() - t0
    report = {
        "stage": "Stage 1 Step 2",
        "elapsed_sec": round(elapsed, 4),
        "isolation_audit": {
            "imports_from_r_dyn_inv_solver": False,
            "imports_from_direct_prony_inverse": False,
            "imports_from_run_stage1_real_audit": False,
            "imports_from_train_baseline": False,
            "dataset_leakage_audits": leakage_audits,
        },
        "statistical_protocol": {
            "ci_method": "Exact Clopper-Pearson 95% two-sided binomial CI (scipy.stats.beta.ppf)",
            "trajectory_vs_frame": "Both independent trajectory-level coverage (unit = trajectory_id) and pooled/mean frame-level in-band fraction are reported.",
            "abstain_semantics": "R-DynInv triggers ABSTAIN when observation leaves the train/val-calibrated physical fidelity polytope (max_c(res_c/delta_c) > 1.0), refusing to issue a false certificate.",
        },
        "summary_by_dataset_method_split": all_summary_rows,
        "per_trajectory": all_per_traj,
    }

    out_json = os.path.join(STAGE1_DIR, "real_data_audit.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    out_csv = os.path.join(STAGE1_DIR, "real_data_audit_summary.csv")
    if all_summary_rows:
        keys = [
            "dataset", "method", "split", "unit",
            "n_independent_trajectories", "n_certified_trajectories", "n_abstained_trajectories", "abstain_rate_pct",
            "traj_covered_count", "traj_coverage_pct", "traj_coverage_clopper_pearson_95ci",
            "uncond_traj_covered_count", "uncond_traj_coverage_pct", "uncond_clopper_pearson_95ci",
            "safe_nonfalse_count", "safe_nonfalse_pct", "safe_clopper_pearson_95ci",
            "pooled_frame_in_enclosure_pct", "mean_per_traj_frame_in_enclosure_pct",
            "worst_max_enclosure_violation", "mean_enclosure_width",
            "mean_traj_point_rmse", "mean_traj_point_mae", "worst_point_max_abs_err", "worst_fwd_closure_diff",
        ]
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in all_summary_rows:
                w.writerow(r)

    print(f"\n[VERIFIED] Real-data 3-way audit saved to {out_json} and {out_csv} in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
