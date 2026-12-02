"""
P62 Stage 1 Prep — Physically Isolated 3D Continuum FEM & Outer-Enclosure Verifier.

Strict P62 Audit Iron Laws:
1. ZERO imports from `fem_visco_3d.py` or `r_dyn_inv_solver.py`.
2. Independently rebuilds the 3D Hex8 mesh, stiffness operators, and quadrature stress/strain
   integrator from `runs/stage1_prep/fem_manifest.json`, then verifies:
   (a) 3D continuum weak-form mechanical equilibrium residual across every timestep;
   (b) Independent re-extraction of all 4 continuum sensor channels from raw displacement U_hist;
   (c) Independent Prony forward residual closure via `verify_dyn_inv.py`;
   (d) Exact outer-enclosure violation check (max_enclosure_violation > 0?) directly against
       raw 3D continuum applied traction p_true;
   (e) Small-sample compliant trajectory-level coverage (k/M, binomial SE, Wilson 95% CI)
       AND frame-level in-enclosure percentage.
"""

import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import skfem as sf
from skfem import BilinearForm, LinearForm
from skfem.helpers import ddot, div, sym_grad, trace

from verify_dyn_inv import summarize_verified_trajectories, verify_dyn_inv_trajectory

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = str(REPO_ROOT / "runs" / "stage1_prep")


@BilinearForm
def indep_vol(u, v, w):
    return w.K0 * div(u) * div(v)


@BilinearForm
def indep_dev(u, v, w):
    eu = sym_grad(u)
    ev = sym_grad(v)
    return 2.0 * w.G0 * (ddot(eu, ev) - (1.0 / 3.0) * trace(eu) * trace(ev))


def rebuild_continuum_operators(manifest: Dict) -> Dict:
    Lx, Ly, Lz = manifest["domain_mm"]
    nx, ny, nz = manifest["mesh_grid"]
    mesh = sf.MeshHex.init_tensor(
        np.linspace(0.0, Lx, nx + 1),
        np.linspace(0.0, Ly, ny + 1),
        np.linspace(0.0, Lz, nz + 1),
    )
    elem = sf.ElementVector(sf.ElementHex1())
    basis = sf.Basis(mesh, elem)

    mat = manifest["material"]
    K0 = float(mat["K0_mpa"])
    G0 = float(mat["G0_mpa"])
    K_vol = sf.asm(indep_vol, basis, K0=K0).tocsc()
    K_dev = sf.asm(indep_dev, basis, G0=G0).tocsc()

    fp = mat["footprint"]
    cx, cy, sig, fp_area = float(fp["cx"]), float(fp["cy"]), float(fp["sigma"]), float(fp["fp_area_mm2"])
    top_facets = mesh.facets_satisfying(lambda x: np.isclose(x[2], Lz))
    fbasis_top = sf.FacetBasis(mesh, elem, facets=top_facets)

    @LinearForm
    def indep_load(v, w):
        psi = np.exp(-((w.x[0] - cx) ** 2 + (w.x[1] - cy) ** 2) / (2.0 * sig ** 2)) / fp_area
        return -psi * v[2]

    f_unit = sf.asm(indep_load, fbasis_top)
    bot_dofs = basis.get_dofs(lambda x: np.isclose(x[2], 0.0)).all()
    free_dofs = basis.complement_dofs(bot_dofs)

    return {
        "mesh": mesh,
        "basis": basis,
        "K_vol": K_vol,
        "K_dev": K_dev,
        "f_unit": f_unit,
        "free_dofs": free_dofs,
        "K0": K0,
        "G0": G0,
        "g_inf": float(mat["prony_deviatoric_g_inf"]),
        "g_modes": [float(g) for g in mat["prony_deviatoric_g_modes"]],
        "tau_modes": [float(t) for t in mat["prony_deviatoric_tau_modes_sec"]],
        "dof_uz_center": int(manifest["readout_indices"]["dof_uz_center"]),
        "dof_uz_off": int(manifest["readout_indices"]["dof_uz_off"]),
        "bot_elem_idx": np.array(manifest["readout_indices"]["bot_elem_idx"], dtype=int),
        "mid_elem_idx": np.array(manifest["readout_indices"]["mid_elem_idx"], dtype=int),
    }


def independently_verify_fem_trajectory(ops: Dict, npz_data: Dict, dt: float) -> Dict[str, float]:
    """
    Independently verify 3D continuum weak-form equilibrium and re-extract all 4
    physical sensor channels directly from raw saved displacement vectors U_hist.
    """
    basis = ops["basis"]
    K_vol = ops["K_vol"]
    K_dev = ops["K_dev"]
    f_unit = ops["f_unit"]
    free = ops["free_dofs"]
    K0, G0, g_inf = ops["K0"], ops["G0"], ops["g_inf"]
    g_modes = ops["g_modes"]
    tau_modes = ops["tau_modes"]
    m_modes = len(g_modes)

    betas = [float(np.exp(-dt / tau)) for tau in tau_modes]
    gammas = [float((1.0 - b) / (dt / tau)) for b, tau in zip(betas, tau_modes)]

    U_hist = npz_data["U_hist"]
    Y_saved = npz_data["Y_channels"]
    p_true = npz_data["p_true"]
    u_prev = npz_data["u_init"].copy()
    r_prev = [npz_data["r_init"][m].copy() for m in range(m_modes)]
    q_prev = [npz_data["q_init"][m].copy() for m in range(m_modes)]
    dev_prev = npz_data["dev_init"].copy()

    dx = basis.dx
    bot_idx = ops["bot_elem_idx"]
    mid_idx = ops["mid_elem_idx"]
    n_steps = len(p_true)

    max_eq_rel = 0.0
    max_ch_diff = 0.0

    for k in range(n_steps):
        u_k = U_hist[k]
        du = u_k - u_prev
        Kdev_du = K_dev @ du
        for m in range(m_modes):
            r_prev[m] = betas[m] * r_prev[m] + g_modes[m] * gammas[m] * Kdev_du

        # Independent weak-form internal force vs external traction residual on free DOFs
        f_int = K_vol @ u_k + g_inf * (K_dev @ u_k) + sum(r_prev)
        f_ext = float(p_true[k]) * f_unit
        eq_res = np.linalg.norm((f_int - f_ext)[free])
        denom = max(float(np.linalg.norm(f_ext[free])), 1.0)
        max_eq_rel = max(max_eq_rel, float(eq_res / denom))

        # Independent 3D quadrature stress & channel re-extraction
        uh = basis.interpolate(u_k)
        gu = uh.grad
        eps = 0.5 * (gu + np.swapaxes(gu, 0, 1))
        tr_eps = eps[0, 0] + eps[1, 1] + eps[2, 2]
        dev_new = eps.copy()
        dev_new[0, 0] -= tr_eps / 3.0
        dev_new[1, 1] -= tr_eps / 3.0
        dev_new[2, 2] -= tr_eps / 3.0
        ddev = dev_new - dev_prev
        for m in range(m_modes):
            q_prev[m] = betas[m] * q_prev[m] + 2.0 * G0 * g_modes[m] * gammas[m] * ddev

        sigma_zz = K0 * tr_eps + 2.0 * G0 * g_inf * dev_new[2, 2] + sum(q[2, 2] for q in q_prev)
        ch_indep = np.array([
            float(-u_k[ops["dof_uz_center"]]),
            float(-u_k[ops["dof_uz_off"]]),
            float(-np.sum(sigma_zz[bot_idx] * dx[bot_idx]) / np.sum(dx[bot_idx])),
            float(np.sum(eps[0, 0][mid_idx] * dx[mid_idx]) / np.sum(dx[mid_idx])),
        ], dtype=np.float64)

        max_ch_diff = max(max_ch_diff, float(np.max(np.abs(ch_indep - Y_saved[:, k]))))
        u_prev = u_k
        dev_prev = dev_new

    return {
        "max_rel_equilibrium_residual": max_eq_rel,
        "max_channel_recompute_diff": max_ch_diff,
    }


def main():
    t0 = time.perf_counter()
    print("=== P62 Stage 1 Prep: Independent 3D Continuum FEM & Outer-Enclosure Verification ===")

    with open(os.path.join(RUN_DIR, "fem_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(os.path.join(RUN_DIR, "fem_rdyninv_solutions.json"), "r", encoding="utf-8") as f:
        sol_meta = json.load(f)

    dt = float(manifest["dt_sec"])
    ops = rebuild_continuum_operators(manifest)

    # Audit split disjointness between calibration and held-out test trajectories
    cal_set = set(sol_meta["calibration_trajectories"])
    test_set = set(s["trajectory_id"] for s in sol_meta["solutions"])
    assert len(cal_set & test_set) == 0, "LEAKAGE: calibration overlaps test trajectories!"

    # Map solution metadata by trajectory_id
    sol_by_tid = {s["trajectory_id"]: s for s in sol_meta["solutions"]}

    fem_physics_audits = []
    verified_test_records = []

    for tmeta in manifest["trajectories"]:
        tid = tmeta["trajectory_id"]
        sp = tmeta["split"]
        npz_path = os.path.join(RUN_DIR, tmeta["npz_path"])
        data = np.load(npz_path)

        # 1) Independent 3D FEM continuum equilibrium & channel re-extraction audit
        phys_audit = independently_verify_fem_trajectory(ops, data, dt=dt)
        fem_physics_audits.append({
            "trajectory_id": tid,
            "split": sp,
            "max_rel_equilibrium_residual": phys_audit["max_rel_equilibrium_residual"],
            "max_channel_recompute_diff": phys_audit["max_channel_recompute_diff"],
        })

        # 2) Independent R-DynInv outer-enclosure & forward residual audit on all held-out trajectories
        if sp == "cal":
            continue

        smeta = sol_by_tid[tid]
        sol_npz = np.load(os.path.join(RUN_DIR, smeta["sol_npz_path"]))
        vrec = verify_dyn_inv_trajectory(
            trajectory_id=tid,
            y_meas=data["Y_channels"],
            dt=dt,
            taus=sol_meta["rdyninv_taus"],
            channels=sol_meta["fitted_channels"],
            p_hat=sol_npz["p_hat"],
            z0_hat=sol_npz["z0_hat"],
            solver_r_star=smeta["r_star"],
            p_lb=sol_npz["p_lb"],
            p_ub=sol_npz["p_ub"],
            p_true=data["p_true"],
            enclosure_tol=1e-9,
        )
        vrec["split"] = sp
        vrec["domain"] = tmeta["domain"]
        vrec["fem_max_rel_eq_residual"] = phys_audit["max_rel_equilibrium_residual"]
        vrec["fem_max_ch_recompute_diff"] = phys_audit["max_channel_recompute_diff"]
        verified_test_records.append(vrec)

        print(
            f"  [VERIFIED] {tid:25s} | {sp:24s} | "
            f"FEM_eq={phys_audit['max_rel_equilibrium_residual']:.2e} | "
            f"max_encl_viol={vrec['max_enclosure_violation']:.2e} N | "
            f"pt_RMSE={vrec['point_rmse']:.4f} N | pt_MaxErr={vrec['point_max_abs_err']:.4f} N | "
            f"mean_width={vrec['mean_enclosure_width']:.4f} N | "
            f"frame_in={100.0*vrec['frame_in_enclosure_frac']:.2f}% | traj_cov={vrec['traj_covered']}"
        )

    # Aggregate strictly by regime (small-sample trajectory-level + frame-level)
    groups: Dict[str, List[Dict]] = {}
    for r in verified_test_records:
        groups.setdefault(r["split"], []).append(r)
        if r["split"].startswith("test_ood"):
            groups.setdefault("test_ood_all", []).append(r)
        groups.setdefault("test_all", []).append(r)

    ordered = [
        "test_id",
        "test_ood_variable_rate",
        "test_ood_hold_relaxation",
        "test_ood_preload_history",
        "test_ood_all",
        "test_all",
    ]
    summary_rows = []
    for gname in ordered:
        if gname not in groups:
            continue
        s = summarize_verified_trajectories(groups[gname])
        s["split"] = gname
        summary_rows.append(s)

    worst_eq = max(a["max_rel_equilibrium_residual"] for a in fem_physics_audits)
    worst_ch = max(a["max_channel_recompute_diff"] for a in fem_physics_audits)
    global_max_viol = max(r["max_enclosure_violation"] for r in verified_test_records)
    any_violation = bool(global_max_viol > 1e-9)
    elapsed = time.perf_counter() - t0

    report = {
        "stage": "Stage 1 Prep",
        "skfem_version": sf.__version__,
        "elapsed_sec": round(elapsed, 4),
        "isolation_audit": {
            "imports_from_fem_solver": False,
            "imports_from_rdyninv_solver": False,
            "cal_test_disjoint_verified": True,
        },
        "fem_continuum_physics_audit": {
            "n_trajectories_checked": len(fem_physics_audits),
            "worst_rel_equilibrium_residual": worst_eq,
            "worst_channel_recompute_diff": worst_ch,
            "per_trajectory": fem_physics_audits,
        },
        "enclosure_global_verdict": {
            "any_enclosure_violation_gt_1e-9": any_violation,
            "global_max_enclosure_violation_N": global_max_viol,
            "total_test_trajectories": len(verified_test_records),
            "total_test_frames": sum(r["n_eval_frames"] for r in verified_test_records),
            "total_violation_frames": sum(r["n_violation_frames"] for r in verified_test_records),
        },
        "summary_by_split": summary_rows,
        "per_trajectory": verified_test_records,
    }

    out_json = os.path.join(RUN_DIR, "fem_enclosure_verification.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    out_csv = os.path.join(RUN_DIR, "fem_enclosure_summary.csv")
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with open(out_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for row in summary_rows:
                writer.writerow(row)

    print("\n=== SUMMARY BY SPLIT (Independent Continuum Enclosure Audit) ===")
    for s in summary_rows:
        print(
            f"  {s['split']:25s} (M={s['n_independent_trajectories']}) | "
            f"TrajCov={s['traj_covered_count']} ({s['traj_coverage_pct']:5.1f}%, SE={s['traj_coverage_binom_se']:.3f}, Wilson95={s['traj_coverage_wilson95_ci']}) | "
            f"FrameIn={s['pooled_frame_in_enclosure_pct']:6.2f}% | "
            f"MaxViol={s['worst_max_enclosure_violation']:.2e} N | "
            f"PtRMSE={s['mean_traj_point_rmse']:.4f} N | MeanWidth={s['mean_enclosure_width']:.4f} N"
        )
    print(
        f"\n[CONTINUUM_AUDIT] worst_FEM_eq={worst_eq:.2e} | worst_ch_diff={worst_ch:.2e} | "
        f"global_max_enclosure_violation={global_max_viol:.2e} N | any_violation={any_violation} | time={elapsed:.3f}s"
    )


if __name__ == "__main__":
    main()
