"""
P62 V2.1 Helper (E16): Export Per-Frame Stage 0 AI Baseline Predictions
=======================================================================
Loads frozen Stage 0 PyTorch checkpoints (`runs/stage0_baseline/checkpoints/*.pt`)
and exports per-frame predictions for every test trajectory (`test_id`, `test_ood_*`)
into `runs/stage0_baseline/per_frame_preds/<dataset>_<model>.npz`.

This enables `src/verify_v2_real_data.py` to evaluate AI baselines (`lstm`, `cnn1d`)
and physics methods (`reg_direct_pwl_inv`, `r_dyn_inv_linear`, `r_dyn_inv_hammerstein`)
on the EXACT SAME `(trajectory_id, original_frame_id)` evaluation set (`eval_indices`),
completely eliminating the REMODEL 33,140 vs 2,230 frame-count mismatch (audit E16).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from models import build_model

PROC_ROOT = REPO_ROOT / "data" / "processed"
STAGE0_ROOT = REPO_ROOT / "runs" / "stage0_baseline"
CKPT_DIR = STAGE0_ROOT / "checkpoints"
OUT_DIR = STAGE0_ROOT / "per_frame_preds"

DATASETS = [
    "remodel_opto_tactile",
    "empa_piezoresistive_elastomer",
    "soft_inductive_tactile",
]
MODELS = ["lstm", "cnn1d"]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")

    for ds in DATASETS:
        ds_dir = PROC_ROOT / ds
        with open(ds_dir / "audit_manifest.json", "r", encoding="utf-8") as f:
            man = json.load(f)

        for mname in MODELS:
            ckpt_path = CKPT_DIR / f"{ds}_{mname}.pt"
            if not ckpt_path.exists():
                raise FileNotFoundError(f"Missing Stage 0 checkpoint: {ckpt_path}")
            ck = torch.load(str(ckpt_path), map_location=device)
            stats = ck["norm_stats"]
            x_mean = np.asarray(stats["x_mean"], dtype=np.float32)
            x_std = np.asarray(stats["x_std"], dtype=np.float32)
            y_mean = float(stats["y_mean"])
            y_std = float(stats["y_std"])

            model = build_model(mname, in_dim=int(ck["in_dim"])).to(device)
            model.load_state_dict(ck["state_dict"])
            model.eval()

            # Compute eps_val_cal strictly from validation trajectories (re-verifying checkpoint)
            val_max_err = 0.0
            preds: Dict[str, np.ndarray] = {}

            with torch.no_grad():
                for meta in man["trajectories"]:
                    sp = meta["split"]
                    tid = meta["trajectory_id"]
                    if sp == "train":
                        continue
                    arr = np.loadtxt(ds_dir / meta["csv_path"], delimiter=",", skiprows=1)
                    y_raw = arr[:, 1].astype(np.float64)
                    X = arr[:, 2:].astype(np.float32)
                    xn = (X - x_mean) / x_std
                    xb = torch.tensor(xn, dtype=torch.float32, device=device).unsqueeze(0)
                    pred_n = model(xb).squeeze(0).cpu().numpy().astype(np.float64)
                    pred_phys = pred_n * y_std + y_mean
                    if sp == "val":
                        val_max_err = max(val_max_err, float(np.max(np.abs(pred_phys - y_raw))))
                    else:
                        preds[f"pred__{tid}"] = pred_phys

            preds["eps_val_cal"] = np.array([val_max_err], dtype=np.float64)
            out_path = OUT_DIR / f"{ds}_{mname}.npz"
            np.savez_compressed(out_path, **preds)
            print(f"[EXPORTED] {out_path.name} | n_test_traj={len(preds)-1} | eps_val_cal={val_max_err:.6f}")


if __name__ == "__main__":
    main()
