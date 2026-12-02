"""
P62 Stage 0 — Independent Verification & Audit Script (Physically Isolated from Training).

Strict Audit Rules enforced:
1. Independently loads raw processed trajectories and `audit_manifest.json` from disk.
2. Independently verifies ZERO trajectory_id / file leakage between train/val and all test splits,
   cross-checking against the checkpoint's recorded `train_trajectory_ids` & `val_trajectory_ids`.
3. Evaluates saved checkpoints strictly causally per independent physical trajectory (`trajectory_id`).
4. Computes all errors (Max Instantaneous Error, RMSE, MAE) directly against un-normalized
   physical ground truth.
5. Computes strict Trajectory-Level Empirical Coverage:
       I_i = 1{ max_k |p_hat_i[k] - p_i[k]| <= eps_nom }
       Coverage = (1 / M) * sum_{i=1..M} I_i
   where M is the number of independent physical trajectories (NEVER frame-level or overlapping windows).
"""

import json
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from models import build_model

PROC_ROOT = os.path.join("data", "processed")
RUN_ROOT = os.path.join("runs", "stage0_baseline")
CKPT_DIR = os.path.join(RUN_ROOT, "checkpoints")

DATASETS = [
    "remodel_opto_tactile",
    "empa_piezoresistive_elastomer",
    "soft_inductive_tactile",
]
MODELS = ["lstm", "cnn1d"]


def audit_split_disjointness(manifest: Dict, ckpt: Dict) -> Dict:
    seen_ids = {}
    seen_paths = {}
    split_ids: Dict[str, set] = {}
    for meta in manifest["trajectories"]:
        tid = meta["trajectory_id"]
        sp = meta["split"]
        cp = meta["csv_path"]
        if tid in seen_ids:
            raise AssertionError(f"LEAKAGE: duplicate trajectory_id {tid}")
        if cp in seen_paths:
            raise AssertionError(f"LEAKAGE: duplicate csv_path {cp}")
        seen_ids[tid] = sp
        seen_paths[cp] = sp
        split_ids.setdefault(sp, set()).add(tid)

    ckpt_train = set(ckpt["train_trajectory_ids"])
    ckpt_val = set(ckpt["val_trajectory_ids"])
    assert ckpt_train == split_ids["train"], "Checkpoint train_trajectory_ids mismatch manifest!"
    assert ckpt_val == split_ids["val"], "Checkpoint val_trajectory_ids mismatch manifest!"
    assert len(ckpt_train & ckpt_val) == 0, "Overlap between train and val!"

    eval_splits = [sp for sp in split_ids if sp not in ("train", "val")]
    for sp in eval_splits:
        assert len(ckpt_train & split_ids[sp]) == 0, f"LEAKAGE: train overlaps {sp}!"
        assert len(ckpt_val & split_ids[sp]) == 0, f"LEAKAGE: val overlaps {sp}!"

    return {
        "disjoint_verified": True,
        "n_train_traj": len(ckpt_train),
        "n_val_traj": len(ckpt_val),
        "eval_splits": {sp: len(split_ids[sp]) for sp in sorted(eval_splits)},
    }


def evaluate_dataset_model(dataset_name: str, model_type: str, device: torch.device):
    ds_dir = os.path.join(PROC_ROOT, dataset_name)
    with open(os.path.join(ds_dir, "audit_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    ckpt_path = os.path.join(CKPT_DIR, f"{dataset_name}_{model_type}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    leakage_audit = audit_split_disjointness(manifest, ckpt)

    feat_names = manifest["feature_names"]
    target_name = manifest["target_name"]
    unit = manifest["target_unit"]
    stats = ckpt["norm_stats"]
    x_mean = np.asarray(stats["x_mean"], dtype=np.float32)
    x_std = np.asarray(stats["x_std"], dtype=np.float32)
    y_mean = float(stats["y_mean"])
    y_std = float(stats["y_std"])
    fs_train = float(stats["y_train_full_scale"])

    model = build_model(model_type, in_dim=len(feat_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Step 1: Run strictly causal physical-unit inference on every non-train trajectory
    per_traj_records = []
    val_max_errs = []

    with torch.no_grad():
        for meta in manifest["trajectories"]:
            sp = meta["split"]
            if sp == "train":
                continue
            df = pd.read_csv(os.path.join(ds_dir, meta["csv_path"]))
            X_raw = df[feat_names].values.astype(np.float32)
            y_true = df[target_name].values.astype(np.float64)

            Xn = (X_raw - x_mean) / x_std
            xb = torch.tensor(Xn, dtype=torch.float32, device=device).unsqueeze(0)
            pred_n = model(xb).squeeze(0).cpu().numpy().astype(np.float64)
            y_pred = pred_n * y_std + y_mean

            abs_err = np.abs(y_pred - y_true)
            max_err = float(np.max(abs_err))
            rmse = float(np.sqrt(np.mean(abs_err ** 2)))
            mae = float(np.mean(abs_err))
            p95_err = float(np.percentile(abs_err, 95))

            if sp == "val":
                val_max_errs.append(max_err)

            per_traj_records.append({
                "dataset": dataset_name,
                "model": model_type,
                "trajectory_id": meta["trajectory_id"],
                "split": sp,
                "domain": meta["domain"],
                "unit": unit,
                "n_samples": int(len(y_true)),
                "duration_sec": meta["duration_sec"],
                "target_max": float(np.max(y_true)),
                "p95_abs_dy_dt": meta["p95_abs_dy_dt"],
                "max_abs_err": max_err,
                "p95_abs_err": p95_err,
                "rmse": rmse,
                "mae": mae,
                "_abs_err_vec": abs_err,  # stripped before serialization
            })

    # Step 2: Define nominal error band radii strictly WITHOUT peeking at test_id / test_ood
    # Primary metrology tolerance: +/- 10% of train full-scale load (model-independent, apples-to-apples)
    eps_10fs = 0.10 * fs_train
    # Tighter metrology tolerance: +/- 5% of train full-scale load
    eps_05fs = 0.05 * fs_train
    # Val-calibrated conformal radius: 1.20 * worst instantaneous error on val split
    eps_val_cal = 1.20 * max(val_max_errs)

    for r in per_traj_records:
        e = r.pop("_abs_err_vec")
        r["eps_nom_10fs"] = round(eps_10fs, 5)
        r["eps_nom_05fs"] = round(eps_05fs, 5)
        r["eps_val_cal"] = round(eps_val_cal, 5)
        r["covered_traj_10fs"] = int(r["max_abs_err"] <= eps_10fs)
        r["covered_traj_05fs"] = int(r["max_abs_err"] <= eps_05fs)
        r["covered_traj_val_cal"] = int(r["max_abs_err"] <= eps_val_cal)
        r["inband_frac_10fs"] = float(np.mean(e <= eps_10fs))
        r["inband_frac_val_cal"] = float(np.mean(e <= eps_val_cal))

    # Step 3: Aggregate strictly at trajectory level by split + aggregate test_ood_all
    groups = {}
    for r in per_traj_records:
        groups.setdefault(r["split"], []).append(r)
        if r["split"].startswith("test_ood"):
            groups.setdefault("test_ood_all", []).append(r)

    ordered_splits = ["val", "test_id"] + sorted([k for k in groups if k.startswith("test_ood") and k != "test_ood_all"]) + ["test_ood_all"]
    summary_rows = []
    for sp in ordered_splits:
        if sp not in groups:
            continue
        recs = groups[sp]
        m = len(recs)
        worst_max_err = float(max(r["max_abs_err"] for r in recs))
        mean_max_err = float(np.mean([r["max_abs_err"] for r in recs]))
        mean_rmse = float(np.mean([r["rmse"] for r in recs]))
        mean_mae = float(np.mean([r["mae"] for r in recs]))

        cov_10_k = sum(r["covered_traj_10fs"] for r in recs)
        cov_05_k = sum(r["covered_traj_05fs"] for r in recs)
        cov_cal_k = sum(r["covered_traj_val_cal"] for r in recs)
        mean_inband_10 = float(np.mean([r["inband_frac_10fs"] for r in recs]))
        mean_inband_cal = float(np.mean([r["inband_frac_val_cal"] for r in recs]))

        row = {
            "dataset": dataset_name,
            "model": model_type,
            "split": sp,
            "unit": unit,
            "n_traj": m,
            "n_samples_total": int(sum(r["n_samples"] for r in recs)),
            "fs_train": round(fs_train, 5),
            "eps_nom_10fs": round(eps_10fs, 5),
            "eps_val_cal": round(eps_val_cal, 5),
            "worst_max_err": round(worst_max_err, 5),
            "mean_traj_max_err": round(mean_max_err, 5),
            "mean_traj_rmse": round(mean_rmse, 5),
            "mean_traj_mae": round(mean_mae, 5),
            "traj_cov_10fs_k": f"{cov_10_k}/{m}",
            "traj_cov_10fs_pct": round(100.0 * cov_10_k / m, 2),
            "traj_cov_05fs_k": f"{cov_05_k}/{m}",
            "traj_cov_05fs_pct": round(100.0 * cov_05_k / m, 2),
            "traj_cov_val_cal_k": f"{cov_cal_k}/{m}",
            "traj_cov_val_cal_pct": round(100.0 * cov_cal_k / m, 2),
            "mean_traj_inband_10fs_pct": round(100.0 * mean_inband_10, 2),
            "mean_traj_inband_val_cal_pct": round(100.0 * mean_inband_cal, 2),
        }
        summary_rows.append(row)

    return leakage_audit, summary_rows, per_traj_records


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P62 Stage 0 Independent Verification & OOD Audit (device={device}) ===")

    all_audits = {}
    all_summary = []
    all_per_traj = []

    for ds in DATASETS:
        print(f"\n-------------------- {ds} --------------------")
        for m in MODELS:
            audit, srows, ptrows = evaluate_dataset_model(ds, m, device)
            all_audits[f"{ds}::{m}"] = audit
            all_summary.extend(srows)
            all_per_traj.extend(ptrows)

            for r in srows:
                print(
                    f"  {m:5s} | {r['split']:28s} (M={r['n_traj']:2d}) | "
                    f"WorstMaxErr={r['worst_max_err']:7.4f} {r['unit']:3s} | "
                    f"RMSE={r['mean_traj_rmse']:6.4f} | MAE={r['mean_traj_mae']:6.4f} | "
                    f"TrajCov@10%FS={r['traj_cov_10fs_k']:5s} ({r['traj_cov_10fs_pct']:5.1f}%) | "
                    f"TrajCov@ValCal={r['traj_cov_val_cal_k']:5s} ({r['traj_cov_val_cal_pct']:5.1f}%)"
                )

    os.makedirs(RUN_ROOT, exist_ok=True)
    report = {
        "stage": "Stage 0",
        "verification_protocol": {
            "physical_isolation": "Evaluated strictly from saved checkpoints and processed trajectory CSVs; never invokes training code.",
            "coverage_definition": "Strict trajectory-level empirical coverage: (1/M) * sum_{i=1..M} 1{max_k |p_hat_i[k] - p_i[k]| <= eps_nom}, where M is independent physical trajectories.",
            "eps_nom_definitions": {
                "eps_nom_10fs": "0.10 * Full-Scale range of train ground truth (model-independent metrology band).",
                "eps_nom_05fs": "0.05 * Full-Scale range of train ground truth (tighter metrology band).",
                "eps_val_cal": "1.20 * worst instantaneous error on val split (zero test peeking; tests whether ID-calibrated safety tube survives OOD).",
            },
        },
        "leakage_audits": all_audits,
        "summary_by_split": all_summary,
        "per_trajectory": all_per_traj,
    }

    rep_path = os.path.join(RUN_ROOT, "verification_report.json")
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    pd.DataFrame(all_summary).to_csv(os.path.join(RUN_ROOT, "summary_table.csv"), index=False)
    pd.DataFrame(all_per_traj).to_csv(os.path.join(RUN_ROOT, "per_trajectory_metrics.csv"), index=False)
    print(f"\nVerification report saved to {rep_path}")
    print(f"Summary table saved to {os.path.join(RUN_ROOT, 'summary_table.csv')}")
    print(f"Per-trajectory table saved to {os.path.join(RUN_ROOT, 'per_trajectory_metrics.csv')}")


if __name__ == "__main__":
    main()
