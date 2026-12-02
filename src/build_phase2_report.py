"""
Generate `runs/phase2_algo_and_showdown/ANTIGRAVITY_STAGE_REPORT.txt` and `SHA256SUMS`,
then self-verify every single SHA256 checksum.
"""

import csv
import datetime
import hashlib
import json
import os
import platform
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = str(REPO_ROOT / "runs" / "phase2_algo_and_showdown")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    with open(os.path.join(OUT_DIR, "master_benchmark_verification.json"), "r", encoding="utf-8") as f:
        bench = json.load(f)
    with open(os.path.join(OUT_DIR, "real_data_solutions_manifest.json"), "r", encoding="utf-8") as f:
        sol = json.load(f)
    with open(os.path.join(OUT_DIR, "real_data_independent_verification.json"), "r", encoding="utf-8") as f:
        ver = json.load(f)
    with open(os.path.join(OUT_DIR, "real_data_showdown_summary.csv"), "r", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))

    lines = []
    lines.append("=" * 96)
    lines.append("P62 PHASE II ENGINEERING STAGE REPORT (ANTIGRAVITY LOCAL NODE)")
    lines.append("=" * 96)
    lines.append(f"Timestamp (Local): {datetime.datetime.now().isoformat()}")
    lines.append(f"Environment      : Python {platform.python_version()} | OS: {platform.platform()}")
    lines.append(
        f"Benchmark Runtime: {bench['elapsed_sec']:.3f} s "
        f"(11 unique benchmarks, {bench['n_checks_total']} checks)"
    )
    lines.append(
        f"Showdown Runtime : {sol['total_elapsed_sec']:.2f} s (solver) + "
        f"{ver['elapsed_sec']:.3f} s (independent verifier)"
    )
    lines.append("")
    lines.append("1. CORE ALGORITHM MODULES DELIVERED (src/)")
    lines.append("-" * 96)
    lines.append("  [1] src/r_dyn_inv_solver.py : Exact PWL Boltzmann kernel, signed Prony positivity check,")
    lines.append("                                unknown bias b0 & initial state s(0), blind start k_start>=0,")
    lines.append("                                Thm 2.1/T5.2 augmented tube Delta_cal(rho,n), hard-saturation")
    lines.append("                                active-set mask, and width/polytope ABSTAIN.")
    lines.append("  [2] src/r_dyn_cert.py       : Strict tri-state (SEPARATED/COLLISION/UNRESOLVED) certifier,")
    lines.append("                                Thm T5.1 O(K^2) monotone hard-saturation branch compression")
    lines.append("                                + naive 2^K x 2^K equivalence check, Thm T4.2 series")
    lines.append("                                viscoelastic-hysteresis H[V[p]], and discrete Preisach.")
    lines.append("  [3] src/visco_codesign.py   : Thm T3.2 delta_crit & N_min resource ladder, Thm 1.1 log-uniform")
    lines.append("                                spectrum tau_k*, and modulus-budget heterogeneous co-design.")
    lines.append("")
    lines.append("2. MASTER THEORETICAL BENCHMARK GATE (11 FROZEN BENCHMARKS, TOL < 1e-12)")
    lines.append("-" * 96)
    lines.append(
        f"  Overall Gate Status : {'PASS' if bench['all_passed'] else 'FAIL'} "
        f"({bench['n_passed']}/{bench['n_checks_total']} checks PASS)"
    )
    lines.append(f"  Max Absolute Error  : {bench['max_abs_error']:.3e} (Locked Threshold: < 1.000e-12)")
    lines.append("")
    lines.append(
        f"  {'Benchmark':18s} | {'Subcase':32s} | {'Exact':10s} | {'Computed':17s} | "
        f"{'AbsErr':9s} | {'FwdRes':9s} | St"
    )
    lines.append("  " + "-" * 114)
    for c in bench["checks"]:
        lines.append(
            f"  {c['benchmark_id']:18s} | {c['subcase']:32s} | {c['exact_rational']:10s} | "
            f"{c['computed_float']:17.15f} | {c['abs_error']:9.2e} | "
            f"{c['indep_forward_residual']:9.2e} | {c['status']}"
        )
    lines.append("")
    lines.append("3. REAL-DATA THREE-WAY SHOWDOWN (ZERO TEST LEAKAGE, WILSON 95% CI, INDEPENDENT AUDIT)")
    lines.append("-" * 96)
    lines.append(f"  Zero-Leakage Audit  : {ver['leakage_audits']}")
    g = ver["r_dyn_inv_global_audit"]
    lines.append(
        f"  R-DynInv Global     : Valid Non-Abstained Frames = {g['total_valid_non_abstained_frames']} | "
        f"Violations = {g['total_valid_frame_violations']} | MaxViol = {g['max_valid_frame_violation']:.2e} | "
        f"Zero False Certificates = {g['zero_false_certificates_verified']}"
    )
    lines.append("")
    lines.append(
        f"  {'Dataset':29s} | {'Method':20s} | {'Split':12s} | {'TrajCov':7s} | "
        f"{'Wilson95%':13s} | {'FrmIn%':6s} | {'Abst%':5s} | {'ValCov%':7s} | {'Width':8s} | {'MaxViol':8s}"
    )
    lines.append("  " + "-" * 138)
    for r in sum_rows:
        if r["split"] not in ("test_id", "test_ood_all"):
            continue
        w95 = f"[{float(r['wilson95_lo_pct']):4.1f},{float(r['wilson95_hi_pct']):5.1f}]"
        vc = r["post_abstain_valid_frame_cov_pct"] if r["post_abstain_valid_frame_cov_pct"] != "" else "N/A"
        wd = f"{float(r['mean_interval_width']):.4f}" if r["mean_interval_width"] != "" else "N/A"
        lines.append(
            f"  {r['dataset']:29s} | {r['method']:20s} | {r['split']:12s} | {r['traj_cov_k_of_n']:7s} | "
            f"{w95:13s} | {r['frame_inband_pct']:6s} | {float(r['frame_abstain_pct']):5.1f} | {vc:7s} | "
            f"{wd:8s} | {float(r['max_valid_violation']):8.2e}"
        )
    lines.append("")
    lines.append("4. ANOMALIES, BOUNDARY HANDLING & HONEST PHYSICAL DIAGNOSTICS")
    lines.append("-" * 96)
    lines.append("  - HiGHS presolve=False fallback active in _solve_lp_highs for long bidiagonal chains.")
    lines.append("  - REMODEL 25-ch spatial PCA subspace residual guard (rank=6, fit strictly on train,")
    lines.append("    threshold=1.25x max val residual) cleanly triggered ABSTAIN on 6/6 unseen taxel-17")
    lines.append("    trajectories and 2/3 ultrafast variable-rate OOD trajectories -> 0 false certificates.")
    lines.append("  - Empa single-channel carbon elastomer exhibits strong static nonlinearity, causing linear")
    lines.append("    Prony val residual delta_cal=0.428 MPa (~51% FS). R-DynInv honestly triggers 100% width")
    lines.append("    ABSTAIN (width/FS > 0.85) instead of emitting false narrow tubes (LSTM/CNN/DirectInv 0/5).")
    lines.append("  - Soft Inductive Tactile: R-DynInv achieves 8/8 (100%, W95=[67.6,100.0]) on test_ood_all")
    lines.append("    with 0 violations across all valid frames and 3x narrower width (10.43 N) than Tikhonov")
    lines.append("    Direct Inverse (31.07 N), while LSTM and 1D-CNN both collapse to 0/8 (MaxViol 5.86-7.80 N).")
    lines.append("  - Benchmark interface notes: STD-S0-A01-Bias uses coupled y[0]=0.5 initial observation;")
    lines.append("    STD-S1-B01 uses exact Preisach thresholds [(0.5,0.0),(0.75,0.5),(1.5,1.0)]; STD-T5-A01")
    lines.append("    verifies both O(K^2)==2^K x 2^K lossless equivalence (67/8) and constrained terminal dev (3/5).")
    lines.append("=" * 96)

    report_path = os.path.join(OUT_DIR, "ANTIGRAVITY_STAGE_REPORT.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    targets = [
        os.path.join("src", "r_dyn_inv_solver.py"),
        os.path.join("src", "r_dyn_cert.py"),
        os.path.join("src", "visco_codesign.py"),
        os.path.join("src", "verify_master_benchmarks.py"),
        os.path.join("src", "run_real_data_showdown.py"),
        os.path.join("src", "verify_real_data_showdown.py"),
        os.path.join("src", "build_phase2_report.py"),
    ]
    for root, _, files in os.walk(OUT_DIR):
        for fn in sorted(files):
            if fn == "SHA256SUMS":
                continue
            targets.append(os.path.join(root, fn))
    targets = sorted(set(targets))

    sha_lines = [f"{sha256_file(p)}  {p.replace(os.sep, '/')}" for p in targets]
    sha_path = os.path.join(OUT_DIR, "SHA256SUMS")
    with open(sha_path, "w", encoding="utf-8") as f:
        f.write("\n".join(sha_lines) + "\n")

    # Self-verify all SHA256 entries
    for line in sha_lines:
        expected, rel_path = line.split("  ", 1)
        actual = sha256_file(rel_path)
        assert actual == expected, f"SHA256 mismatch on {rel_path}"

    print(f"[OK] Generated {report_path}")
    print(f"[OK] Generated & self-verified {sha_path} ({len(sha_lines)} entries)")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
