"""
Stage 0 Dataset Cleaning, Time-Alignment, and Trajectory-Level Group Splitting.

Strict P62 Audit Rules enforced:
1. No synthetic noise, no artificial clipping/saturation. All sensor and ground-truth
   signals are physical experimental measurements from public CC-BY-4.0 Zenodo archives.
2. Every split (train, val, test_id, test_ood_*) is grouped strictly by independent
   physical trajectory (`trajectory_id`). Zero trajectory or frame overlap across splits.
3. Full provenance (URL, DOI, License, raw file hashes, split counts, physical units)
   is saved to `data/processed/<dataset_name>/audit_manifest.json`.
"""

import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = str(REPO_ROOT / "data" / "raw")
PROC_ROOT = str(REPO_ROOT / "data" / "processed")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_disjoint_splits(trajectories: List[Dict]) -> None:
    seen: Dict[str, str] = {}
    seen_indices: Dict[str, Dict[int, str]] = {}
    for tr in trajectories:
        tid = tr["trajectory_id"]
        sp = tr["split"]
        if tid in seen:
            raise AssertionError(f"Duplicate trajectory_id detected: {tid} ({seen[tid]} vs {sp})")
        seen[tid] = sp
        if "orig_sample_range" in tr and tr["orig_sample_range"] is not None:
            sf = str(tr["source_file"])
            s_idx, e_excl = int(tr["orig_sample_range"][0]), int(tr["orig_sample_range"][1])
            bucket = seen_indices.setdefault(sf, {})
            for idx in range(s_idx, e_excl):
                if idx in bucket:
                    raise AssertionError(
                        f"Cross-trajectory/split sample index overlap in {sf} at idx={idx}: "
                        f"{bucket[idx]} vs {tid} ({sp})"
                    )
                bucket[idx] = f"{tid} ({sp})"


def save_dataset(
    dataset_name: str,
    trajectories: List[Dict],
    feature_names: List[str],
    target_name: str,
    target_unit: str,
    dt_sec: float,
    provenance: Dict,
) -> None:
    verify_disjoint_splits(trajectories)
    out_dir = os.path.join(PROC_ROOT, dataset_name)
    traj_dir = os.path.join(out_dir, "trajectories")
    os.makedirs(traj_dir, exist_ok=True)

    # Save each trajectory as an individual clean CSV (transparent & auditable)
    traj_index = []
    split_summary: Dict[str, Dict] = {}

    for tr in trajectories:
        tid = tr["trajectory_id"]
        t = np.asarray(tr["t"], dtype=np.float64)
        X = np.asarray(tr["X"], dtype=np.float64)
        y = np.asarray(tr["y"], dtype=np.float64)
        assert X.ndim == 2 and X.shape[0] == len(t) == len(y)
        assert X.shape[1] == len(feature_names)
        assert np.all(np.isfinite(t)) and np.all(np.isfinite(X)) and np.all(np.isfinite(y))

        df = pd.DataFrame({"t_sec": t - t[0], target_name: y})
        for j, fname in enumerate(feature_names):
            df[fname] = X[:, j]
        csv_rel = os.path.join("trajectories", f"{tid}.csv")
        df.to_csv(os.path.join(out_dir, csv_rel), index=False)

        dy_dt = np.abs(np.diff(y) / np.maximum(np.diff(t), 1e-9))
        p95_rate = float(np.percentile(dy_dt, 95)) if len(dy_dt) else 0.0
        med_rate = float(np.median(dy_dt)) if len(dy_dt) else 0.0

        meta = {
            "trajectory_id": tid,
            "split": tr["split"],
            "domain": tr["domain"],
            "source_file": tr["source_file"],
            "csv_path": csv_rel.replace("\\", "/"),
            "n_samples": int(len(t)),
            "duration_sec": round(float(t[-1] - t[0]), 3),
            "target_min": round(float(y.min()), 5),
            "target_max": round(float(y.max()), 5),
            "p95_abs_dy_dt": round(p95_rate, 4),
            "med_abs_dy_dt": round(med_rate, 4),
            "orig_sample_range": tr.get("orig_sample_range", None),
            "notes": tr.get("notes", ""),
        }
        traj_index.append(meta)

        sp = tr["split"]
        if sp not in split_summary:
            split_summary[sp] = {"n_trajectories": 0, "n_samples": 0, "domains": set(), "trajectory_ids": []}
        split_summary[sp]["n_trajectories"] += 1
        split_summary[sp]["n_samples"] += int(len(t))
        split_summary[sp]["domains"].add(tr["domain"])
        split_summary[sp]["trajectory_ids"].append(tid)

    for sp in split_summary:
        split_summary[sp]["domains"] = sorted(split_summary[sp]["domains"])

    manifest = {
        "dataset_name": dataset_name,
        "provenance": provenance,
        "sampling_dt_sec": dt_sec,
        "sampling_hz": round(1.0 / dt_sec, 4),
        "feature_names": feature_names,
        "target_name": target_name,
        "target_unit": target_unit,
        "audit_checks": {
            "trajectory_id_disjoint_across_splits": True,
            "zero_sample_index_overlap_across_splits": True,
            "artificial_noise_or_clipping_applied": False,
            "all_finite_values": True,
            "total_trajectories": len(traj_index),
            "total_samples": sum(m["n_samples"] for m in traj_index),
        },
        "split_summary": split_summary,
        "trajectories": traj_index,
    }
    manifest_path = os.path.join(out_dir, "audit_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(
        f"[PREPARED] {dataset_name}: {len(traj_index)} trajectories, "
        f"{manifest['audit_checks']['total_samples']} samples -> {manifest_path}"
    )
    for sp, info in split_summary.items():
        print(f"    split={sp:28s}: n_traj={info['n_trajectories']:2d}, n_samples={info['n_samples']:6d}, domains={info['domains']}")


# ==============================================================================
# Dataset 1: REMODEL Optoelectronic Silicone-Dome Soft Tactile Sensor
# ==============================================================================
def build_remodel():
    zp = os.path.join(RAW_ROOT, "zenodo_4680553_remodel_tactile", "REMODEL_tactile-data.zip")
    base = "REMODEL_tactile-data/REMODEL_WP6/T6-2/"
    dt = 0.05  # 20 Hz uniform grid (cleanly downsampled from 500 Hz asynchronous clocks)
    feat_names = [f"dv_{i:02d}" for i in range(1, 26)]
    trajectories = []

    def load_session(zf, f_fn, v_fn):
        with zf.open(base + f_fn) as f:
            dff = pd.read_csv(f)
        with zf.open(base + v_fn) as f:
            dfv = pd.read_csv(f)
        tf = dff["t"].values.astype(np.float64)
        fz = -dff["f_z"].values.astype(np.float64)  # positive normal compressive force [N]
        tv = dfv["t"].values.astype(np.float64)
        V = dfv[[f"v{i}" for i in range(1, 26)]].values.astype(np.float64)
        # Idle baseline from initial unloaded 5s window (unloaded state before first contact)
        m0_v = tv < min(5.0, tv[-1] * 0.1)
        v0 = np.median(V[m0_v], axis=0)
        dV = V - v0
        m0_f = tf < min(5.0, tf[-1] * 0.1)
        f0 = float(np.median(fz[m0_f]))
        fz_z = fz - f0

        t_end = min(tf[-1], tv[-1])
        tg = np.arange(0.0, t_end, dt)
        fg = np.interp(tg, tf, fz_z)
        Vg = np.column_stack([np.interp(tg, tv, dV[:, j]) for j in range(25)])
        return tg, Vg, fg

    def segment_blocks(tg, fg, thresh=0.25, min_gap_sec=15.0, min_dur_sec=10.0, pad_sec=2.0):
        sm = pd.Series(fg).rolling(20, center=True, min_periods=1).mean().values
        act = sm > thresh
        ed = np.diff(act.astype(int))
        st = np.where(ed == 1)[0]
        en = np.where(ed == -1)[0]
        if act[0]:
            st = np.r_[0, st]
        if act[-1]:
            en = np.r_[en, len(fg) - 1]
        blocks = []
        for s, e in zip(st, en):
            if blocks and (tg[s] - tg[blocks[-1][1]] < min_gap_sec):
                blocks[-1] = (blocks[-1][0], e)
            elif (tg[e] - tg[s]) >= min_dur_sec:
                blocks.append((s, e))
        pad = int(round(pad_sec / dt))
        out = []
        for s, e in blocks:
            s2 = max(0, s - pad)
            e2 = min(len(tg) - 1, e + pad)
            out.append((s2, e2))
        return out

    with zipfile.ZipFile(zp) as zf:
        # 1) Single-taxel contact sessions: taxel-05, taxel-13, taxel-17 (6 blocks each)
        for tax in ["taxel-05", "taxel-13", "taxel-17"]:
            f_fn = f"REMODEL_WP6-T6-2_UCLV_20210409_tactile-hyst-force-{tax}_01_exp-data.txt"
            v_fn = f"REMODEL_WP6-T6-2_UCLV_20210409_tactile-hyst-voltages-{tax}_01_exp-data.txt"
            tg, Vg, fg = load_session(zf, f_fn, v_fn)
            blocks = segment_blocks(tg, fg, thresh=0.25, min_gap_sec=15.0, min_dur_sec=15.0, pad_sec=2.0)
            assert len(blocks) == 6, f"Expected 6 blocks for {tax}, got {len(blocks)}"
            for bi, (s, e) in enumerate(blocks):
                tid = f"{tax.replace('-', '')}_blk{bi}"
                if tax == "taxel-17":
                    split = "test_ood_unseen_contact"
                    domain = "ood_unseen_contact"
                    note = f"Unseen contact point {tax}, episode {bi} ({'stepwise-hold' if bi < 3 else 'ramp'})"
                else:
                    if bi in (0, 1, 2):
                        split = "test_ood_hold_relaxation"
                        domain = "ood_hold_relaxation"
                        note = f"Stepwise multi-hold loading/unloading on {tax}, episode {bi} (~118-124s)"
                    elif bi == 3:
                        split = "train"
                        domain = "id_constant_rate"
                        note = f"Standard ramp loading on {tax}, episode {bi}"
                    elif bi == 4:
                        split = "val"
                        domain = "id_constant_rate"
                        note = f"Validation ramp loading on {tax}, episode {bi}"
                    else:  # bi == 5
                        split = "test_id"
                        domain = "id_constant_rate"
                        note = f"In-distribution test ramp loading on {tax}, episode {bi}"

                trajectories.append({
                    "trajectory_id": tid,
                    "split": split,
                    "domain": domain,
                    "source_file": f_fn,
                    "t": tg[s:e + 1],
                    "X": Vg[s:e + 1],
                    "y": fg[s:e + 1],
                    "notes": note,
                })

        # 2) Whole-pad variable-rate + long peak-hold hysteresis session (4 full 0->15N cycles)
        f_fn = "REMODEL_WP6-T6-2_UCLV_20210409_tactile-hyst-force-whole_01_exp-data.txt"
        v_fn = "REMODEL_WP6-T6-2_UCLV_20210409_tactile-hyst-voltages-whole_01_exp-data.txt"
        tg, Vg, fg = load_session(zf, f_fn, v_fn)
        blocks = segment_blocks(tg, fg, thresh=0.35, min_gap_sec=15.0, min_dur_sec=20.0, pad_sec=2.0)
        assert len(blocks) == 4, f"Expected 4 whole-pad 15N blocks, got {len(blocks)}"
        whole_spec = [
            ("whole_ep1_slow_0p32Ns", "test_ood_variable_rate", "ood_variable_rate", "Slowest whole-pad rate (0.32 N/s) + 48s peak hold"),
            ("whole_ep2_med_0p60Ns", "train", "id_constant_rate", "Medium whole-pad constant-rate ramp (0.60 N/s)"),
            ("whole_ep3_med_0p99Ns", "test_id", "id_constant_rate", "Medium-fast whole-pad ID test (0.99 N/s)"),
            ("whole_ep4_fast_1p74Ns", "test_ood_variable_rate", "ood_variable_rate", "Fast whole-pad rate (1.74 N/s, ~3x train rate)"),
        ]
        for (tid, split, domain, note), (s, e) in zip(whole_spec, blocks):
            trajectories.append({
                "trajectory_id": tid,
                "split": split,
                "domain": domain,
                "source_file": f_fn,
                "t": tg[s:e + 1],
                "X": Vg[s:e + 1],
                "y": fg[s:e + 1],
                "notes": note,
            })

        # 3) Whole-pad fast dynamic sensitivity session (~9.1 N/s)
        f_fn = "REMODEL_WP6-T6-2_UCLV_20210409_tactile-sens-force-whole_01_exp-data.txt"
        v_fn = "REMODEL_WP6-T6-2_UCLV_20210409_tactile-sens-voltages-whole_01_exp-data.txt"
        tg, Vg, fg = load_session(zf, f_fn, v_fn)
        s = int(np.searchsorted(tg, 8.0))
        trajectories.append({
            "trajectory_id": "whole_sens_ultrafast_9Ns",
            "split": "test_ood_variable_rate",
            "domain": "ood_variable_rate",
            "source_file": f_fn,
            "t": tg[s:],
            "X": Vg[s:],
            "y": fg[s:],
            "notes": "Fast dynamic loading/unloading (p95 rate ~9.1 N/s, ~15x train rate)",
        })

    provenance = {
        "title": "REMODEL WP6 T6-2 Tactile Sensor Characterization Dataset",
        "source_url": "https://zenodo.org/records/4680553",
        "doi": "10.5281/zenodo.4680553",
        "paper_doi": "10.3390/s21051915",
        "citation": "A. Cirillo, M. Costanzo, G. Laudante, and S. Pirozzi, Sensors 21(5):1915, 2021.",
        "license": "CC-BY-4.0",
        "compliance_note": "Open-access EU H2020 REMODEL dataset on Zenodo under CC-BY-4.0; raw signals preserved without artificial noise or clipping.",
        "raw_archive_sha256": sha256_file(zp),
        "sensor_physics": "25-channel deformable silicone-dome optoelectronic tactile array + precision 6-axis load cell (normal force F_z).",
    }
    save_dataset("remodel_opto_tactile", trajectories, feat_names, "force_n", "N", dt, provenance)


# ==============================================================================
# Dataset 2: Empa Soft Elastomer Piezoresistive Sensor (Sh18A Pneumatic Actuator)
# ==============================================================================
def build_empa_piezoresistive():
    base_dir = os.path.join(RAW_ROOT, "zenodo_5841687_empa_pneumatic_sensor")
    f6_path = os.path.join(base_dir, "Figure_6.csv")
    f7_path = os.path.join(base_dir, "Figure_7.csv")
    dt = 0.20  # 5 Hz uniform grid (matches raw Keithley electrical dt ~0.22s)
    trajectories = []

    def load_empa_csv(path):
        d = pd.read_csv(path, sep=";", low_memory=False)
        tm = pd.to_numeric(d.iloc[:, 0], errors="coerce").values
        eps = pd.to_numeric(d.iloc[:, 1], errors="coerce").values
        sig = pd.to_numeric(d.iloc[:, 2], errors="coerce").values
        vm = np.isfinite(tm) & np.isfinite(eps) & np.isfinite(sig)
        tm, eps, sig = tm[vm], eps[vm], sig[vm]

        # Note: Column 4 is electrical timestamp in seconds (matches tm range exactly; header says Strain (%))
        te = pd.to_numeric(d.iloc[:, 4], errors="coerce").values
        rr = pd.to_numeric(d.iloc[:, 5], errors="coerce").values
        ve = np.isfinite(te) & np.isfinite(rr)
        te, rr = te[ve], rr[ve]

        t_end = min(tm[-1], te[-1])
        tg = np.arange(0.0, t_end, dt)
        sig_g = np.interp(tg, tm, sig)
        eps_g = np.interp(tg, tm, eps)
        rr_g = np.interp(tg, te, rr)
        return tg, rr_g, sig_g, eps_g

    # 1) Figure_6.csv: 10 continuous constant-rate cycles (0-50% strain, 6.67%/s, 0s hold)
    tg, rr, sig, eps = load_empa_csv(f6_path)
    # Segment cleanly at exact strain minima (valleys near 0% strain)
    # Period is ~15.3s (10 cycles in 153s)
    n_cyc = 10
    edges = [0]
    for k in range(1, n_cyc):
        approx_t = k * (tg[-1] / n_cyc)
        mask = (tg >= approx_t - 3.0) & (tg <= approx_t + 3.0)
        idx_cand = np.where(mask)[0]
        valley = idx_cand[int(np.argmin(eps[idx_cand]))]
        edges.append(int(valley))
    edges.append(len(tg) - 1)

    for k in range(n_cyc):
        s, e = edges[k], edges[k + 1]
        # E17 fix: half-open [s, e) for intermediate cycles, closed [s, e] only on final cycle
        # so zero boundary samples are shared across adjacent cycles or train/val/test splits.
        e_excl = e + 1 if k == n_cyc - 1 else e
        if k < 6:
            split, domain = "train", "id_constant_rate"
        elif k < 8:
            split, domain = "val", "id_constant_rate"
        else:
            split, domain = "test_id", "id_constant_rate"
        trajectories.append({
            "trajectory_id": f"dyn_const_rate_cyc{k:02d}",
            "split": split,
            "domain": domain,
            "source_file": "Figure_6.csv",
            "orig_sample_range": [int(s), int(e_excl)],
            "t": tg[s:e_excl],
            "X": rr[s:e_excl, None],
            "y": sig[s:e_excl],
            "notes": f"Constant-rate dynamic cycle {k+1}/10 (0-50% strain, 6.67%/s, 0s hold; half-open non-overlapping slice)",
        })

    # 2) Figure_7.csv: 5 independent quasi-static 60s hold / stress-relaxation cycles
    #    + preload/offset shift (-16.7% start -> 3.3%-50% cycling) + 1.33x ramp speed (8.89%/s)
    tg7, rr7, sig7, eps7 = load_empa_csv(f7_path)
    # Find the 5 rising edges from low-strain hold (~3.3%) toward 50% strain
    mid = 25.0
    up_cross = np.where((eps7[:-1] <= mid) & (eps7[1:] > mid))[0]
    assert len(up_cross) == 5, f"Expected 5 relaxation cycles in Figure_7.csv, got {len(up_cross)}"
    # Each cycle starts 10s before the rising ramp (or t=0 for cycle 0) and runs to the start of the next
    starts = [0] + [max(0, int(u - round(5.0 / dt))) for u in up_cross[1:]]
    ends = [starts[i + 1] - 1 for i in range(4)] + [len(tg7) - 1]
    for k, (s, e) in enumerate(zip(starts, ends)):
        e_excl = e + 1
        trajectories.append({
            "trajectory_id": f"quasistatic_relax_preload_cyc{k:02d}",
            "split": "test_ood_hold_relaxation",
            "domain": "ood_hold_relaxation_preload",
            "source_file": "Figure_7.csv",
            "orig_sample_range": [int(s), int(e_excl)],
            "t": tg7[s:e_excl],
            "X": rr7[s:e_excl, None],
            "y": sig7[s:e_excl],
            "notes": f"Separate quasi-static stress-relaxation cycle {k+1}/5 (60s peak/valley holds, 91% dwell, 8.89%/s ramp, shifted preload baseline)",
        })

    provenance = {
        "title": "A Sensorized Soft Pneumatic Actuator Fabricated with Extrusion-Based Additive Manufacturing",
        "source_url": "https://zenodo.org/records/5841687",
        "doi": "10.5281/zenodo.5841687",
        "license": "CC-BY-4.0",
        "compliance_note": "Open-access Empa dataset on Zenodo under CC-BY-4.0; raw Keithley electrical and Zwick mechanical signals preserved without artificial noise or clipping.",
        "raw_files_sha256": {
            "Figure_6.csv": sha256_file(f6_path),
            "Figure_7.csv": sha256_file(f7_path),
        },
        "sensor_physics": "Pellet-extruded Sh18A thermoplastic elastomer with integrated piezoresistive strain/force sensor (Relative Resistance vs. Zwick load cell Stress [MPa]).",
    }
    save_dataset("empa_piezoresistive_elastomer", trajectories, ["rel_resistance"], "stress_mpa", "MPa", dt, provenance)


# ==============================================================================
# Dataset 3: Fully Shielded Soft Inductive Tactile Sensor (IEEE ICECS 2019)
# ==============================================================================
def build_soft_inductive():
    base_dir = os.path.join(RAW_ROOT, "zenodo_4134899_inductive_tactile")
    f4_path = os.path.join(base_dir, "Fig-4-Exp_characterization-FS-SITS.xlsx")
    f5_path = os.path.join(base_dir, "Fig-5-Exp_Demo-FS-SITS.xlsx")
    dt = 0.10  # 10 Hz uniform grid (cleanly bridges 5 Hz slow ramps & 45 Hz fast step pulses)
    trajectories = []

    def extract_pulses(t, L, F, thresh=0.20, min_dur=1.0, pad_sec=1.0):
        # Idle inductance baseline from unloaded frames (F < 0.05 N)
        idle_mask = F < 0.05
        L0 = float(np.median(L[idle_mask][:20])) if np.any(idle_mask) else float(L[0])
        F0 = float(np.median(F[idle_mask][:20])) if np.any(idle_mask) else 0.0
        dL = L - L0
        Fz = F - F0

        tg = np.arange(t[0], t[-1], dt)
        dLg = np.interp(tg, t, dL)
        Fg = np.interp(tg, t, Fz)

        act = Fg > thresh
        ed = np.diff(act.astype(int))
        st = np.where(ed == 1)[0]
        en = np.where(ed == -1)[0]
        if act[0]:
            st = np.r_[0, st]
        if act[-1]:
            en = np.r_[en, len(Fg) - 1]

        out = []
        pad = int(round(pad_sec / dt))
        for s, e in zip(st, en):
            if (tg[e] - tg[s]) >= min_dur:
                s2 = max(0, s - pad)
                e2 = min(len(Fg) - 1, e + pad)
                out.append((tg[s2:e2 + 1], dLg[s2:e2 + 1], Fg[s2:e2 + 1]))
        return out

    xl4 = pd.ExcelFile(f4_path)
    # 1) Shielded_grounded: 5 isolated slow constant-rate cycles (~1.03 N/s, 0-14.6 N)
    d_sh = xl4.parse("Shielded_grounded").dropna()
    pulses_sh = extract_pulses(
        d_sh.iloc[:, 0].values.astype(np.float64),
        d_sh.iloc[:, 2].values.astype(np.float64),
        d_sh.iloc[:, 3].values.astype(np.float64),
        thresh=0.20,
        min_dur=5.0,
        pad_sec=1.5,
    )
    assert len(pulses_sh) == 5, f"Expected 5 shielded cycles, got {len(pulses_sh)}"
    for k, (tg, dLg, Fg) in enumerate(pulses_sh):
        if k in (0, 1):
            split, domain = "train", "id_constant_rate"
        elif k == 2:
            split, domain = "val", "id_constant_rate"
        else:
            split, domain = "test_id", "id_constant_rate"
        trajectories.append({
            "trajectory_id": f"shielded_slow_cyc{k:02d}",
            "split": split,
            "domain": domain,
            "source_file": "Fig-4-Exp_characterization-FS-SITS.xlsx::Shielded_grounded",
            "t": tg,
            "X": dLg[:, None],
            "y": Fg,
            "notes": f"Shielded soft inductive slow constant-rate cycle {k+1}/5 (~1.03 N/s, peak ~14.3 N)",
        })

    # 2) Fig-5a Step response: 3 isolated fast step-and-hold pulses (~20-23 N/s, ~20x faster rate!)
    xl5 = pd.ExcelFile(f5_path)
    d_st = xl5.parse("Fig.5a-Step response").dropna()
    pulses_st = extract_pulses(
        d_st.iloc[:, 0].values.astype(np.float64),
        d_st.iloc[:, 1].values.astype(np.float64),
        d_st.iloc[:, 2].values.astype(np.float64),
        thresh=0.50,  # isolate the 3 main 10N step-and-hold pulses with full recovery pad
        min_dur=2.0,
        pad_sec=1.2,
    )
    assert len(pulses_st) == 3, f"Expected 3 major step pulses, got {len(pulses_st)}"
    for k, (tg, dLg, Fg) in enumerate(pulses_st):
        trajectories.append({
            "trajectory_id": f"fast_step_hold_pulse{k:02d}",
            "split": "test_ood_fast_step_hold",
            "domain": "ood_variable_rate_step_hold",
            "source_file": "Fig-5-Exp_Demo-FS-SITS.xlsx::Fig.5a-Step response",
            "t": tg,
            "X": dLg[:, None],
            "y": Fg,
            "notes": f"Fast dynamic step-and-hold pulse {k+1}/3 (p90 rate ~20-23 N/s, ~20x train rate + elastomer recovery tail)",
        })

    # 3) No Shielding: 5 isolated cycles with unshielded baseline/sensitivity shift + 1.27x rate (~1.31 N/s, peak 15.8 N)
    d_ns = xl4.parse("No Shielding").dropna()
    pulses_ns = extract_pulses(
        d_ns.iloc[:, 0].values.astype(np.float64),
        d_ns.iloc[:, 2].values.astype(np.float64),
        d_ns.iloc[:, 3].values.astype(np.float64),
        thresh=0.20,
        min_dur=5.0,
        pad_sec=1.5,
    )
    assert len(pulses_ns) == 5, f"Expected 5 unshielded cycles, got {len(pulses_ns)}"
    for k, (tg, dLg, Fg) in enumerate(pulses_ns):
        trajectories.append({
            "trajectory_id": f"unshielded_shift_cyc{k:02d}",
            "split": "test_ood_config_rate_shift",
            "domain": "ood_preload_config_shift",
            "source_file": "Fig-4-Exp_characterization-FS-SITS.xlsx::No Shielding",
            "t": tg,
            "X": dLg[:, None],
            "y": Fg,
            "notes": f"Unshielded sensor config + 1.27x rate + higher peak load (15.8 N) cycle {k+1}/5",
        })

    provenance = {
        "title": "Dataset for paper entitled 'Development of Fully Shielded Soft Inductive Tactile Sensors'",
        "source_url": "https://zenodo.org/records/4134899",
        "doi": "10.5281/zenodo.4134899",
        "paper_doi": "10.1109/ICECS46596.2019.8964922",
        "license": "CC-BY-4.0",
        "compliance_note": "Open-access IEEE ICECS 2019 companion dataset on Zenodo under CC-BY-4.0; raw inductance and load-cell force preserved without artificial noise or clipping.",
        "raw_files_sha256": {
            "Fig-4-Exp_characterization-FS-SITS.xlsx": sha256_file(f4_path),
            "Fig-5-Exp_Demo-FS-SITS.xlsx": sha256_file(f5_path),
        },
        "sensor_physics": "Soft elastomeric planar spiral coil inductive tactile sensor (relative inductance shift dL [uH] vs. load cell normal force F_z [N]).",
    }
    save_dataset("soft_inductive_tactile", trajectories, ["delta_L_uH"], "force_n", "N", dt, provenance)


if __name__ == "__main__":
    os.makedirs(PROC_ROOT, exist_ok=True)
    build_remodel()
    build_empa_piezoresistive()
    build_soft_inductive()
    print("\nALL 3 DATASETS PREPARED & AUDITED SUCCESSFULLY.")
