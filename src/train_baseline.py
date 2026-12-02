"""
P62 Stage 0 — Black-Box Hysteresis Baseline Trainer (Physically Isolated from Verification).

Strict Audit Rules:
- Reads ONLY `train` and `val` trajectories from `data/processed/<dataset>/audit_manifest.json`.
- NEVER accesses `test_id` or `test_ood_*` splits.
- Computes normalization stats strictly on `train` split only.
- Saves best-val checkpoints and training logs under `runs/stage0_baseline/`.
"""

import json
import os
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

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
SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_val_only(dataset_name: str) -> Tuple[Dict, List[Dict], List[Dict]]:
    ds_dir = os.path.join(PROC_ROOT, dataset_name)
    with open(os.path.join(ds_dir, "audit_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    feat_names = manifest["feature_names"]
    target_name = manifest["target_name"]
    train_trajs, val_trajs = [], []

    for meta in manifest["trajectories"]:
        sp = meta["split"]
        if sp not in ("train", "val"):
            continue  # STRICT ISOLATION: never load test_id or test_ood_*
        df = pd.read_csv(os.path.join(ds_dir, meta["csv_path"]))
        X = df[feat_names].values.astype(np.float32)
        y = df[target_name].values.astype(np.float32)
        item = {"trajectory_id": meta["trajectory_id"], "X": X, "y": y}
        if sp == "train":
            train_trajs.append(item)
        else:
            val_trajs.append(item)

    return manifest, train_trajs, val_trajs


def compute_train_stats(train_trajs: List[Dict]) -> Dict[str, np.ndarray]:
    X_all = np.concatenate([t["X"] for t in train_trajs], axis=0)
    y_all = np.concatenate([t["y"] for t in train_trajs], axis=0)
    x_mean = X_all.mean(axis=0)
    x_std = np.where(X_all.std(axis=0) < 1e-8, 1.0, X_all.std(axis=0))
    y_mean = float(y_all.mean())
    y_std = float(y_all.std()) if float(y_all.std()) > 1e-8 else 1.0
    y_min = float(y_all.min())
    y_max = float(y_all.max())
    return {
        "x_mean": x_mean.astype(np.float32),
        "x_std": x_std.astype(np.float32),
        "y_mean": y_mean,
        "y_std": y_std,
        "y_train_min": y_min,
        "y_train_max": y_max,
        "y_train_full_scale": y_max - y_min,
    }


def train_one(
    dataset_name: str,
    model_type: str,
    device: torch.device,
    epochs: int = 350,
    lr: float = 3e-3,
) -> Dict:
    set_seed(SEED)
    manifest, train_trajs, val_trajs = load_train_val_only(dataset_name)
    stats = compute_train_stats(train_trajs)
    in_dim = len(manifest["feature_names"])

    # Prepare normalized full-trajectory tensors on GPU
    def norm_list(trajs):
        out = []
        for tr in trajs:
            xn = (tr["X"] - stats["x_mean"]) / stats["x_std"]
            yn = (tr["y"] - stats["y_mean"]) / stats["y_std"]
            out.append((
                tr["trajectory_id"],
                torch.tensor(xn, dtype=torch.float32, device=device).unsqueeze(0),
                torch.tensor(yn, dtype=torch.float32, device=device).unsqueeze(0),
                tr["y"],
            ))
        return out

    tr_tensors = norm_list(train_trajs)
    va_tensors = norm_list(val_trajs)

    model = build_model(model_type, in_dim=in_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.MSELoss()

    best_val_rmse = float("inf")
    best_epoch = -1
    best_state = None
    best_val_mae = float("inf")
    best_val_max_err = float("inf")

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        # Trajectory-balanced MSE loss so short & long constant-rate trajectories contribute evenly
        losses = []
        for _, xb, yb, _ in tr_tensors:
            pred = model(xb)
            losses.append(criterion(pred, yb))
        loss = torch.stack(losses).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()
        scheduler.step()

        # Validation evaluation in physical units
        model.eval()
        with torch.no_grad():
            va_rmses, va_maes, va_maxs = [], [], []
            for _, xb, _, y_raw in va_tensors:
                pred_n = model(xb).squeeze(0).cpu().numpy()
                pred_phys = pred_n * stats["y_std"] + stats["y_mean"]
                err = np.abs(pred_phys - y_raw)
                va_rmses.append(float(np.sqrt(np.mean(err ** 2))))
                va_maes.append(float(np.mean(err)))
                va_maxs.append(float(np.max(err)))
            mean_va_rmse = float(np.mean(va_rmses))
            mean_va_mae = float(np.mean(va_maes))
            max_va_err = float(np.max(va_maxs))

        if mean_va_rmse < best_val_rmse:
            best_val_rmse = mean_va_rmse
            best_val_mae = mean_va_mae
            best_val_max_err = max_va_err
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    elapsed = time.perf_counter() - t0
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt_path = os.path.join(CKPT_DIR, f"{dataset_name}_{model_type}.pt")
    torch.save(
        {
            "dataset_name": dataset_name,
            "model_type": model_type,
            "in_dim": in_dim,
            "feature_names": manifest["feature_names"],
            "target_name": manifest["target_name"],
            "target_unit": manifest["target_unit"],
            "seed": SEED,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "state_dict": best_state,
            "norm_stats": {
                "x_mean": stats["x_mean"].tolist(),
                "x_std": stats["x_std"].tolist(),
                "y_mean": stats["y_mean"],
                "y_std": stats["y_std"],
                "y_train_min": stats["y_train_min"],
                "y_train_max": stats["y_train_max"],
                "y_train_full_scale": stats["y_train_full_scale"],
            },
            "train_trajectory_ids": [t["trajectory_id"] for t in train_trajs],
            "val_trajectory_ids": [t["trajectory_id"] for t in val_trajs],
            "val_best_traj_mean_rmse": best_val_rmse,
            "val_best_traj_mean_mae": best_val_mae,
            "val_best_worst_max_err": best_val_max_err,
        },
        ckpt_path,
    )

    rec = {
        "dataset": dataset_name,
        "model": model_type,
        "device": str(device),
        "n_params": n_params,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "train_time_sec": round(elapsed, 3),
        "n_train_traj": len(train_trajs),
        "n_val_traj": len(val_trajs),
        "target_unit": manifest["target_unit"],
        "val_traj_mean_rmse": round(best_val_rmse, 5),
        "val_traj_mean_mae": round(best_val_mae, 5),
        "val_worst_max_err": round(best_val_max_err, 5),
        "checkpoint": ckpt_path.replace("\\", "/"),
    }
    print(
        f"[TRAINED] {dataset_name:30s} | {model_type:5s} | params={n_params:6d} | "
        f"best_ep={best_epoch:3d}/{epochs} | val_RMSE={best_val_rmse:.4f} {manifest['target_unit']} | "
        f"val_MAE={best_val_mae:.4f} | val_MaxErr={best_val_max_err:.4f} | time={elapsed:.2f}s"
    )
    return rec


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== P62 Stage 0 Baseline Training (device={device}) ===")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    logs = []
    for ds in DATASETS:
        for m in MODELS:
            rec = train_one(ds, m, device=device, epochs=350, lr=3e-3)
            logs.append(rec)

    os.makedirs(RUN_ROOT, exist_ok=True)
    log_path = os.path.join(RUN_ROOT, "train_logs.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "stage": "Stage 0",
                "seed": SEED,
                "device": str(device),
                "isolation_note": "train_baseline.py accessed ONLY train and val splits; test_id and test_ood_* were never loaded.",
                "runs": logs,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nTraining logs saved to {log_path}")


if __name__ == "__main__":
    main()
