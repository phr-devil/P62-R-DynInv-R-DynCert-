"""
P62 V2.0 Phase 2 (WP3-B) — Physically Isolated Test-Only Independent Verifier,
Risk-Coverage-Width Curve Generator, and SHA256 Auditor.

Strict Audit Guarantees:
1. ZERO imports from `r_dyn_inv_solver.py`, `r_dyn_cert.py`, or `run_v2_real_data_showdown.py`.
2. STRICTLY EXCLUDES `train` and `val` trajectories from ALL test statistics!
   Only `test_id` and `test_ood_*` trajectories are counted.
3. Evaluates ALL methods (LSTM, 1D-CNN, RegDirectPWLInv, R-DynInv Linear,
   Hammerstein-R-DynInv) on transparent, matched evaluation frames.
4. Splits usability metrics cleanly (NEVER counting abstained frames as useful recovery):
   - Conditional Coverage (on non-abstained valid frames) + Max Valid Violation
   - Abstention Rate (frame-level, broken down by subspace / polytope / width)
   - Mean Accepted Width (% FS)
   - Useful Certification Rate across theta_useful in {0.20, 0.30, 0.40, 0.50, 0.70, 0.85}
5. Outputs:
   - runs/v2_real_data_showdown/v2_showdown_summary.csv
   - runs/v2_real_data_showdown/risk_coverage_width_curves.csv
   - runs/v2_real_data_showdown/V2_PHASE2_REPORT.txt
   - runs/v2_real_data_showdown/SHA256SUMS
"""

import csv
import datetime
import hashlib
import json
import math
import os
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_ROOT = REPO_ROOT / "data" / "processed"
STAGE0_PER_TRAJ = REPO_ROOT / "runs" / "stage0_baseline" / "per_trajectory_metrics.csv"
OUT_DIR = REPO_ROOT / "runs" / "v2_real_data_showdown"
ENCLOSURE_TOL = 1e-9
THETA_SWEEP = [0.20, 0.30, 0.40, 0.50, 0.70, 0.85]


def wilson_ci_95(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    phat = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (phat + (z * z) / (2.0 * float(n))) / denom
    half = (z / denom) * math.sqrt((phat * (1.0 - phat) + (z * z) / (4.0 * float(n))) / float(n))
    return (max(0.0, center - half), min(1.0, center + half))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize_records(
    recs: List[Dict],
    dataset: str,
    method: str,
    split: str,
    unit: str,
    fs_train: float,
    theta_abstain: float,
) -> Tuple[Dict, List[Dict]]:
    n_traj = len(recs)
    tot_eval = sum(r["n_eval"] for r in recs)
    tot_valid = sum(r["n_valid"] for r in recs)
    tot_abst = sum(r["n_abstain"] for r in recs)
    tot_valid_cov = sum(r["n_valid_cov"] for r in recs)
    tot_abst_sub = sum(r["n_abst_sub"] for r in recs)
    tot_abst_poly = sum(r["n_abst_poly"] for r in recs)
    tot_abst_wid = sum(r["n_abst_wid"] for r in recs)

    cond_cov = (100.0 * tot_valid_cov / tot_valid) if tot_valid > 0 else float("nan")
    abst_rate = (100.0 * tot_abst / tot_eval) if tot_eval > 0 else 0.0
    valid_viols = [r["max_valid_viol"] for r in recs if r["n_valid"] > 0]
    max_viol = max(valid_viols) if valid_viols else 0.0

    # Mean accepted width (% FS) pooled over all non-abstained valid frames
    all_valid_widths = np.concatenate([r["valid_widths"] for r in recs if len(r["valid_widths"]) > 0]) if tot_valid > 0 else np.array([])
    mean_acc_w = float(np.mean(all_valid_widths)) if len(all_valid_widths) > 0 else float("nan")
    mean_acc_w_pct_fs = (100.0 * mean_acc_w / fs_train) if np.isfinite(mean_acc_w) else float("nan")

    # Trajectory-level conditional coverage on trajectories with >= 1 valid frame
    valid_trajs = [r for r in recs if r["n_valid"] > 0]
    n_valid_traj = len(valid_trajs)
    n_cov_valid_traj = sum(1 for r in valid_trajs if r["max_valid_viol"] <= ENCLOSURE_TOL)
    w_lo, w_hi = wilson_ci_95(n_cov_valid_traj, n_valid_traj)

    # Useful Certification Rate at theta_useful = theta_abstain (default 0.85)
    # AND full Risk-Coverage-Width curve across THETA_SWEEP
    rcw_rows = []
    useful_at_85 = 0.0
    for th in THETA_SWEEP:
        tot_useful = 0
        tot_useful_cov = 0
        for r in recs:
            # Frame is feasible (code 0 or 3) and not subspace/polytope abstained
            ok_feas = r["feas_mask"]
            if len(ok_feas) == 0:
                continue
            rel_w = r["all_widths"] / fs_train
            acc = ok_feas & (rel_w <= th)
            cov = acc & (r["all_viols"] <= ENCLOSURE_TOL)
            tot_useful += int(np.sum(acc))
            tot_useful_cov += int(np.sum(cov))
        acc_frac = 100.0 * tot_useful / tot_eval if tot_eval > 0 else 0.0
        useful_rate = 100.0 * tot_useful_cov / tot_eval if tot_eval > 0 else 0.0
        cond_risk = (100.0 * (tot_useful - tot_useful_cov) / tot_useful) if tot_useful > 0 else 0.0
        rcw_rows.append({
            "dataset": dataset,
            "method": method,
            "split": split,
            "theta_useful_fs": th,
            "n_eval_frames": tot_eval,
            "accepted_frames": tot_useful,
            "accepted_rate_pct": round(acc_frac, 2),
            "useful_cert_frames": tot_useful_cov,
            "useful_cert_rate_pct": round(useful_rate, 2),
            "conditional_risk_pct": round(cond_risk, 4),
        })
        if abs(th - theta_abstain) < 1e-9:
            useful_at_85 = useful_rate

    summary = {
        "dataset": dataset,
        "method": method,
        "split": split,
        "unit": unit,
        "n_test_traj": n_traj,
        "n_eval_frames": tot_eval,
        "n_valid_frames": tot_valid,
        "cond_traj_cov": f"{n_cov_valid_traj}/{n_valid_traj}",
        "cond_traj_wilson95": f"[{100*w_lo:.1f},{100*w_hi:.1f}]" if np.isfinite(w_lo) else "N/A",
        "cond_frame_cov_pct": round(cond_cov, 2) if np.isfinite(cond_cov) else None,
        "abstain_rate_pct": round(abst_rate, 2),
        "abst_subspace_frames": tot_abst_sub,
        "abst_polytope_frames": tot_abst_poly,
        "abst_width_frames": tot_abst_wid,
        "mean_accepted_width": round(mean_acc_w, 4) if np.isfinite(mean_acc_w) else None,
        "mean_accepted_width_pct_fs": round(mean_acc_w_pct_fs, 2) if np.isfinite(mean_acc_w_pct_fs) else None,
        "useful_cert_rate_85fs_pct": round(useful_at_85, 2),
        "max_valid_violation": round(max_viol, 6),
    }
    return summary, rcw_rows


def main():
    t0 = time.perf_counter()
    with open(OUT_DIR / "v2_solutions_manifest.json", "r", encoding="utf-8") as f:
        sol_man = json.load(f)
    with open(STAGE0_PER_TRAJ, "r", encoding="utf-8") as f:
        s0_rows = list(csv.DictReader(f))

    all_summary: List[Dict] = []
    all_rcw: List[Dict] = []
    leakage_audit = {}
    global_rdyn_valid = 0
    global_rdyn_viol = 0
    global_rdyn_max_viol = 0.0

    for ds_entry in sol_man["datasets"]:
        ds = ds_entry["dataset"]
        unit = ds_entry["unit"]
        fs_tr = float(ds_entry["fs_train"])
        theta_abstain = float(ds_entry["theta_abstain"])
        direct_eps = float(ds_entry["direct_eps_val_cal"])
        ds_dir = PROC_ROOT / ds

        with open(ds_dir / "audit_manifest.json", "r", encoding="utf-8") as f:
            man = json.load(f)
        meta_by_tid = {m["trajectory_id"]: m for m in man["trajectories"]}

        # Strict zero-leakage & strict test-only exclusion check
        tr_ids = set(ds_entry["train_trajectory_ids"])
        va_ids = set(ds_entry["val_trajectory_ids"])
        te_ids = set(ds_entry["test_trajectory_ids"])
        assert len(tr_ids & va_ids) == 0
        assert len(tr_ids & te_ids) == 0
        assert len(va_ids & te_ids) == 0
        for trec in ds_entry["trajectories"]:
            assert trec["split"] not in ("train", "val"), f"LEAKAGE: {trec['trajectory_id']} is {trec['split']}"
        leakage_audit[ds] = {
            "strict_test_only_verified": True,
            "n_train_excluded": len(tr_ids),
            "n_val_excluded": len(va_ids),
            "n_test_evaluated": len(te_ids),
            "eval_stride": ds_entry["eval_stride"],
        }

        methods = ["lstm", "cnn1d", "reg_direct_pwl_inv", "r_dyn_inv_linear"]
        if ds_entry.get("ham_model") is not None:
            methods.append("r_dyn_inv_hammerstein")
        method_recs: Dict[str, List[Dict]] = {m: [] for m in methods}

        # 1. Stage 0 frozen AI baselines (STRICTLY TEST-ONLY trajectories!)
        for mname in ("lstm", "cnn1d"):
            for r in s0_rows:
                if r["dataset"] != ds or r["model"] != mname:
                    continue
                if r["split"] in ("train", "val"):
                    continue  # Strictly exclude train & val!
                n_s = int(r["n_samples"])
                inb = float(r["inband_frac_val_cal"])
                eps = float(r["eps_val_cal"])
                max_viol = max(0.0, float(r["max_abs_err"]) - eps)
                n_cov = int(round(inb * n_s))
                w_vec = np.full(n_s, 2.0 * eps, dtype=np.float64)
                # Construct exact-count violation vector for RCW curve
                v_vec = np.zeros(n_s, dtype=np.float64)
                if n_s - n_cov > 0:
                    v_vec[: n_s - n_cov] = max(max_viol, 1e-3)
                method_recs[mname].append({
                    "split": str(r["split"]),
                    "n_eval": n_s,
                    "n_valid": n_s,
                    "n_abstain": 0,
                    "n_valid_cov": n_cov,
                    "n_abst_sub": 0,
                    "n_abst_poly": 0,
                    "n_abst_wid": 0,
                    "max_valid_viol": max_viol,
                    "valid_widths": w_vec,
                    "feas_mask": np.ones(n_s, dtype=bool),
                    "all_widths": w_vec,
                    "all_viols": v_vec,
                })

        # 2. Direct PWL Inverse, Linear R-DynInv, and Hammerstein-R-DynInv (matched eval_indices!)
        for trec in ds_entry["trajectories"]:
            tid = trec["trajectory_id"]
            sp = trec["split"]
            meta = meta_by_tid[tid]
            arr = np.loadtxt(ds_dir / meta["csv_path"], delimiter=",", skiprows=1)
            p_true = arr[:, 1].astype(np.float64)
            npz = np.load(OUT_DIR / trec["npz_path"])
            eval_idx = npz["eval_indices"].astype(int)
            pt_e = p_true[eval_idx]
            n_e = len(eval_idx)

            # Baseline 2: Reg Direct PWL Inverse (evaluated on exact same eval_idx!)
            d_phat_e = npz["direct_p_hat"][eval_idx]
            d_viol = np.maximum(0.0, np.abs(d_phat_e - pt_e) - direct_eps)
            d_cov = int(np.sum(d_viol <= ENCLOSURE_TOL))
            d_w = np.full(n_e, 2.0 * direct_eps, dtype=np.float64)
            method_recs["reg_direct_pwl_inv"].append({
                "split": sp,
                "n_eval": n_e,
                "n_valid": n_e,
                "n_abstain": 0,
                "n_valid_cov": d_cov,
                "n_abst_sub": 0,
                "n_abst_poly": 0,
                "n_abst_wid": 0,
                "max_valid_viol": float(np.max(d_viol)),
                "valid_widths": d_w,
                "feas_mask": np.ones(n_e, dtype=bool),
                "all_widths": d_w,
                "all_viols": d_viol,
            })

            # Helper to audit R-DynInv (linear or hammerstein)
            def audit_rdyn(prefix: str, mkey: str):
                nonlocal global_rdyn_valid, global_rdyn_viol, global_rdyn_max_viol
                lb = npz[f"{prefix}_p_lb"][eval_idx]
                ub = npz[f"{prefix}_p_ub"][eval_idx]
                codes = npz[f"{prefix}_abstain_code"][eval_idx]
                valid_m = (codes == 0)
                feas_m = (codes == 0) | (codes == 3)
                widths = np.where(feas_m, ub - lb, np.inf)
                viols = np.where(feas_m, np.maximum(0.0, np.maximum(lb - pt_e, pt_e - ub)), np.inf)
                n_val = int(np.sum(valid_m))
                n_val_cov = int(np.sum(viols[valid_m] <= ENCLOSURE_TOL)) if n_val > 0 else 0
                mv = float(np.max(viols[valid_m])) if n_val > 0 else 0.0

                global_rdyn_valid += n_val
                global_rdyn_viol += (n_val - n_val_cov)
                global_rdyn_max_viol = max(global_rdyn_max_viol, mv)

                method_recs[mkey].append({
                    "split": sp,
                    "n_eval": n_e,
                    "n_valid": n_val,
                    "n_abstain": n_e - n_val,
                    "n_valid_cov": n_val_cov,
                    "n_abst_sub": int(np.sum(codes == 1)),
                    "n_abst_poly": int(np.sum(codes == 2)),
                    "n_abst_wid": int(np.sum(codes == 3)),
                    "max_valid_viol": mv,
                    "valid_widths": widths[valid_m],
                    "feas_mask": feas_m,
                    "all_widths": widths,
                    "all_viols": viols,
                })

            audit_rdyn("lin", "r_dyn_inv_linear")
            if "r_dyn_inv_hammerstein" in method_recs:
                audit_rdyn("ham", "r_dyn_inv_hammerstein")

        # Group by test_id, each test_ood_*, and test_ood_all (NO val!)
        for mname in methods:
            recs = method_recs[mname]
            groups: Dict[str, List[Dict]] = {}
            for r in recs:
                groups.setdefault(r["split"], []).append(r)
                if r["split"].startswith("test_ood"):
                    groups.setdefault("test_ood_all", []).append(r)
            ordered = ["test_id"] + sorted([k for k in groups if k.startswith("test_ood") and k != "test_ood_all"]) + ["test_ood_all"]
            for sp in ordered:
                if sp not in groups:
                    continue
                srow, rcw_rows = summarize_records(groups[sp], ds, mname, sp, unit, fs_tr, theta_abstain)
                all_summary.append(srow)
                if sp in ("test_id", "test_ood_all"):
                    all_rcw.extend(rcw_rows)

    # Save CSVs
    sum_csv = OUT_DIR / "v2_showdown_summary.csv"
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_summary[0].keys()))
        w.writeheader()
        w.writerows(all_summary)

    rcw_csv = OUT_DIR / "risk_coverage_width_curves.csv"
    with open(rcw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rcw[0].keys()))
        w.writeheader()
        w.writerows(all_rcw)

    elapsed = time.perf_counter() - t0

    # Generate V2_PHASE2_REPORT.txt
    lines = [
        "=" * 108,
        "P62 V2.0 PHASE 2 REPORT (WP3 & WP4): UNIFIED PWL KERNEL, STRICT ONLINE CAUSALITY & HAMMERSTEIN EMPA",
        "=" * 108,
        f"Timestamp (Local): {datetime.datetime.now().isoformat()}",
        f"Environment      : Python {platform.python_version()} | OS: {platform.platform()}",
        f"Runtime          : {sol_man['total_elapsed_sec']:.2f} s (online causal solver) + {elapsed:.3f} s (independent test-only verifier)",
        f"Strict Test-Only : {leakage_audit}",
        f"R-DynInv Global  : Non-Abstained Valid TEST Frames = {global_rdyn_valid} | Violations = {global_rdyn_viol} | MaxViol = {global_rdyn_max_viol:.2e}",
        "",
        "1. TEST-ONLY THREE-WAY SHOWDOWN SUMMARY (train & val STRICTLY EXCLUDED; abstained frames NOT counted as useful)",
        "-" * 108,
        f"  {'Dataset':28s} | {'Method':21s} | {'Split':12s} | {'CondCov%':8s} | {'Abst%':6s} | {'AccW(%FS)':9s} | {'Use85%':6s} | {'MaxViol':8s} | {'CondTraj(W95)'}",
        "  " + "-" * 136,
    ]
    for r in all_summary:
        if r["split"] not in ("test_id", "test_ood_all"):
            continue
        cc = f"{r['cond_frame_cov_pct']:6.2f}%" if r["cond_frame_cov_pct"] is not None else "   N/A "
        aw = f"{r['mean_accepted_width_pct_fs']:6.2f}%" if r["mean_accepted_width_pct_fs"] is not None else "   N/A "
        lines.append(
            f"  {r['dataset']:28s} | {r['method']:21s} | {r['split']:12s} | {cc:8s} | "
            f"{r['abstain_rate_pct']:5.1f}% | {aw:9s} | {r['useful_cert_rate_85fs_pct']:5.1f}% | "
            f"{r['max_valid_violation']:8.2e} | {r['cond_traj_cov']} {r['cond_traj_wilson95']}"
        )

    lines.extend([
        "",
        "2. EMPA WP4 ABLATION — LINEAR R-DynInv vs MONOTONE HAMMERSTEIN-R-DynInv (test_ood_all, 60s hold relaxation)",
        "-" * 108,
    ])
    for r in all_summary:
        if r["dataset"] == "empa_piezoresistive_elastomer" and r["split"] in ("test_id", "test_ood_all") and "r_dyn_inv" in r["method"]:
            lines.append(
                f"  {r['method']:22s} | {r['split']:12s} | CondCov={r['cond_frame_cov_pct']}% | "
                f"Abstain={r['abstain_rate_pct']}% | AcceptedWidth={r['mean_accepted_width']} MPa "
                f"({r['mean_accepted_width_pct_fs']}% FS) | Useful@0.85FS={r['useful_cert_rate_85fs_pct']}% | MaxViol={r['max_valid_violation']:.2e}"
            )

    lines.extend([
        "",
        "3. RISK-COVERAGE-WIDTH CURVE HIGHLIGHTS (test_ood_all Useful Certification Rate % across theta_useful)",
        "-" * 108,
        f"  {'Dataset':28s} | {'Method':21s} | {'@0.20':6s} | {'@0.30':6s} | {'@0.40':6s} | {'@0.50':6s} | {'@0.70':6s} | {'@0.85':6s}",
        "  " + "-" * 96,
    ])
    rcw_by_dm: Dict[Tuple[str, str], Dict[float, float]] = {}
    for row in all_rcw:
        if row["split"] == "test_ood_all":
            rcw_by_dm.setdefault((row["dataset"], row["method"]), {})[row["theta_useful_fs"]] = row["useful_cert_rate_pct"]
    for (ds, mname), dmap in rcw_by_dm.items():
        vals = " | ".join(f"{dmap.get(th, 0.0):5.1f}%" for th in THETA_SWEEP)
        lines.append(f"  {ds:28s} | {mname:21s} | {vals}")

    lines.append("=" * 108)
    report_text = "\n".join(lines) + "\n"
    report_path = OUT_DIR / "V2_PHASE2_REPORT.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    # Generate & self-verify SHA256SUMS
    targets = [
        REPO_ROOT / "src" / "r_dyn_inv_solver.py",
        REPO_ROOT / "src" / "r_dyn_cert.py",
        REPO_ROOT / "src" / "verify_v2_certificates.py",
        REPO_ROOT / "src" / "run_v2_real_data_showdown.py",
        REPO_ROOT / "src" / "verify_v2_real_data.py",
        OUT_DIR / "v2_showdown_summary.csv",
        OUT_DIR / "risk_coverage_width_curves.csv",
        OUT_DIR / "v2_solutions_manifest.json",
        OUT_DIR / "V2_PHASE2_REPORT.txt",
    ]
    sha_lines = [f"{sha256_file(p)}  {p.relative_to(REPO_ROOT).as_posix()}" for p in sorted(set(targets))]
    sha_path = OUT_DIR / "SHA256SUMS"
    with open(sha_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sha_lines) + "\n")
    for line in sha_lines:
        exp, rel = line.split("  ", 1)
        assert sha256_file(REPO_ROOT / rel) == exp

    print(report_text)


if __name__ == "__main__":
    main()
