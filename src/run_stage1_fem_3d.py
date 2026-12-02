"""
P62 Stage 1 Step 3 — 3D Deviatoric-Prony Viscoelastic Continuum FEM Validation
(Python 3.12 + scikit-fem 12.0.2 + Sparse State-Space R-DynInv vs Direct Prony Inverse).

Regimes simulated (12 independent 3D continuum trajectories, 2 cal + 10 held-out test):
- cal (M=2)                  : Standard constant-rate calibration ramps (ONLY split used to fit Prony & delta_c)
- test_id (M=2)              : Held-out constant-rate ramps
- test_ood_quasistatic (M=2) : Quasi-static slow loading (0.25x rate, long viscoelastic creep)
- test_ood_fast_ramp (M=2)   : Fast dynamic cyclic / ramp loading (4x-5x rate)
- test_ood_step_hold (M=2)   : Sharp step-and-hold stress relaxation
- test_ood_preload (M=2)     : Non-zero initial preload + active 3D internal deviatoric stress q_m(0) != 0

Physical Isolation Notice:
- Independent 3D weak-form equilibrium verification, quadrature channel re-extraction,
  outer-enclosure violation check (max_enclosure_violation == 0?), and Clopper-Pearson 95% CI
  aggregation are executed exclusively in `src/verify_stage1_fem_3d.py`.
"""

import json
import os
import time
from typing import Dict, List

import numpy as np
from scipy.sparse.linalg import splu
import skfem as sf
from skfem import BilinearForm, LinearForm
from skfem.helpers import ddot, div, sym_grad, trace
from skfem.models.elasticity import lame_parameters

from direct_prony_inverse import direct_prony_inverse_filter
from r_dyn_inv_solver import fit_prony_channel_lp, solve_r_dyn_inv_enclosure_lp

STAGE1_DIR = os.path.join("runs", "stage1")
FEM_DATA_DIR = os.path.join(STAGE1_DIR, "fem_3d_data")


@BilinearForm
def a_volumetric(u, v, w):
    return w.K0 * div(u) * div(v)


@BilinearForm
def a_deviatoric(u, v, w):
    eps_u = sym_grad(u)
    eps_v = sym_grad(v)
    return 2.0 * w.G0 * (ddot(eps_u, eps_v) - (1.0 / 3.0) * trace(eps_u) * trace(eps_v))


def gaussian_footprint(x, y, cx=10.0, cy=10.0, sigma=4.5):
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * sigma ** 2))


def build_3d_elastomer_model():
    xs = np.linspace(0.0, 20.0, 9)
    ys = np.linspace(0.0, 20.0, 9)
    zs = np.linspace(0.0, 8.0, 5)
    mesh = sf.MeshHex.init_tensor(xs, ys, zs)
    elem = sf.ElementVector(sf.ElementHex1())
    basis = sf.Basis(mesh, elem)

    E0 = 1.20
    nu = 0.40
    lam0, mu0 = lame_parameters(E0, nu)
    G0 = float(mu0)
    K0 = float(lam0 + (2.0 / 3.0) * mu0)

    g_inf = 0.50
    g_modes = [0.30, 0.20]
    tau_modes = [0.35, 2.50]

    K_vol = sf.asm(a_volumetric, basis, K0=K0).tocsc()
    K_dev = sf.asm(a_deviatoric, basis, G0=G0).tocsc()

    top_facets = mesh.facets_satisfying(lambda x: np.isclose(x[2], 8.0))
    fbasis_top = sf.FacetBasis(mesh, elem, facets=top_facets)

    @sf.Functional
    def footprint_integral(w):
        return gaussian_footprint(w.x[0], w.x[1])

    fp_area = float(footprint_integral.assemble(fbasis_top))

    @LinearForm
    def l_unit_normal_load(v, w):
        psi = gaussian_footprint(w.x[0], w.x[1]) / fp_area
        return -psi * v[2]

    f_unit = sf.asm(l_unit_normal_load, fbasis_top)
    bot_dofs = basis.get_dofs(lambda x: np.isclose(x[2], 0.0)).all()
    free_dofs = basis.complement_dofs(bot_dofs)

    coords = mesh.p
    node_center = int(np.argmin(np.linalg.norm(coords - np.array([[10.0], [10.0], [8.0]]), axis=0)))
    node_off = int(np.argmin(np.linalg.norm(coords - np.array([[15.0], [10.0], [8.0]]), axis=0)))
    dof_uz_center = int(basis.nodal_dofs[2, node_center])
    dof_uz_off = int(basis.nodal_dofs[2, node_off])

    elem_centers = coords[:, mesh.t].mean(axis=1)
    bot_elem_mask = (
        (elem_centers[2] < 2.1)
        & (elem_centers[0] >= 5.0) & (elem_centers[0] <= 15.0)
        & (elem_centers[1] >= 5.0) & (elem_centers[1] <= 15.0)
    )
    mid_elem_mask = (
        (elem_centers[2] >= 2.0) & (elem_centers[2] <= 6.0)
        & (elem_centers[0] >= 5.0) & (elem_centers[0] <= 15.0)
        & (elem_centers[1] >= 5.0) & (elem_centers[1] <= 15.0)
    )

    return {
        "mesh": mesh,
        "basis": basis,
        "E0": E0,
        "nu": nu,
        "G0": G0,
        "K0": K0,
        "g_inf": g_inf,
        "g_modes": g_modes,
        "tau_modes": tau_modes,
        "K_vol": K_vol,
        "K_dev": K_dev,
        "f_unit": f_unit,
        "free_dofs": free_dofs,
        "fp_area": fp_area,
        "dof_uz_center": dof_uz_center,
        "dof_uz_off": dof_uz_off,
        "node_center": node_center,
        "node_off": node_off,
        "bot_elem_idx": np.where(bot_elem_mask)[0],
        "mid_elem_idx": np.where(mid_elem_mask)[0],
    }


def extract_channels_from_state(model: Dict, u: np.ndarray, q_qp_list: List[np.ndarray]) -> np.ndarray:
    basis = model["basis"]
    K0, G0, g_inf = model["K0"], model["G0"], model["g_inf"]
    ch0 = float(-u[model["dof_uz_center"]])
    ch1 = float(-u[model["dof_uz_off"]])

    uh = basis.interpolate(u)
    gu = uh.grad
    eps = 0.5 * (gu + np.swapaxes(gu, 0, 1))
    tr_eps = eps[0, 0] + eps[1, 1] + eps[2, 2]
    e_zz = eps[2, 2] - tr_eps / 3.0
    sigma_zz = K0 * tr_eps + 2.0 * G0 * g_inf * e_zz + sum(q[2, 2] for q in q_qp_list)

    dx = basis.dx
    bot_idx = model["bot_elem_idx"]
    mid_idx = model["mid_elem_idx"]
    ch2 = float(-np.sum(sigma_zz[bot_idx] * dx[bot_idx]) / np.sum(dx[bot_idx]))
    ch3 = float(np.sum(eps[0, 0][mid_idx] * dx[mid_idx]) / np.sum(dx[mid_idx]))
    return np.array([ch0, ch1, ch2, ch3], dtype=np.float64)


def simulate_3d_fem_trajectory(model: Dict, p_profile: np.ndarray, dt: float, p_warmup: np.ndarray = None) -> Dict:
    basis = model["basis"]
    K_vol, K_dev, f_unit, free = model["K_vol"], model["K_dev"], model["f_unit"], model["free_dofs"]
    G0, g_inf, g_modes, tau_modes = model["G0"], model["g_inf"], model["g_modes"], model["tau_modes"]
    m_modes = len(g_modes)

    betas = [float(np.exp(-dt / tau)) for tau in tau_modes]
    gammas = [float((1.0 - b) / (dt / tau)) for b, tau in zip(betas, tau_modes)]
    g_eff = g_inf + sum(g * gam for g, gam in zip(g_modes, gammas))

    K_eff = (K_vol + g_eff * K_dev).tocsc()
    lu = splu(K_eff[free, :][:, free].tocsc())

    n_dofs = basis.N
    nelems = model["mesh"].nelements
    nqp = basis.dx.shape[1]

    u_prev = np.zeros(n_dofs, dtype=np.float64)
    r_prev = [np.zeros(n_dofs, dtype=np.float64) for _ in range(m_modes)]
    q_prev = [np.zeros((3, 3, nelems, nqp), dtype=np.float64) for _ in range(m_modes)]
    dev_prev = np.zeros((3, 3, nelems, nqp), dtype=np.float64)

    def step_once(p_val: float):
        nonlocal u_prev, r_prev, q_prev, dev_prev
        rhs = p_val * f_unit
        for m in range(m_modes):
            rhs = rhs + g_modes[m] * gammas[m] * (K_dev @ u_prev) - betas[m] * r_prev[m]
        u_new = np.zeros(n_dofs, dtype=np.float64)
        u_new[free] = lu.solve(rhs[free])

        du = u_new - u_prev
        Kdev_du = K_dev @ du
        for m in range(m_modes):
            r_prev[m] = betas[m] * r_prev[m] + g_modes[m] * gammas[m] * Kdev_du

        uh = basis.interpolate(u_new)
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

        u_prev = u_new
        dev_prev = dev_new
        return u_new

    if p_warmup is not None and len(p_warmup) > 0:
        for pw in p_warmup:
            step_once(float(pw))

    u_init = u_prev.copy()
    r_init = np.stack([rv.copy() for rv in r_prev], axis=0)
    q_init = np.stack([qv.copy() for qv in q_prev], axis=0)
    dev_init = dev_prev.copy()

    n_steps = len(p_profile)
    U_hist = np.zeros((n_steps, n_dofs), dtype=np.float64)
    Y_hist = np.zeros((4, n_steps), dtype=np.float64)
    for k in range(n_steps):
        u_k = step_once(float(p_profile[k]))
        U_hist[k, :] = u_k
        Y_hist[:, k] = extract_channels_from_state(model, u_k, q_prev)

    return {
        "u_init": u_init,
        "r_init": r_init,
        "q_init": q_init,
        "dev_init": dev_init,
        "U_hist": U_hist,
        "Y_hist": Y_hist,
        "p_true": np.asarray(p_profile, dtype=np.float64),
    }


def build_trajectory_suite(dt: float = 0.05, n_steps: int = 70) -> List[Dict]:
    t = np.arange(n_steps) * dt  # 0 .. 3.45 s
    T = t[-1]

    def tri_ramp(t_arr, peak, t_peak, t_end):
        up = np.clip(t_arr / t_peak, 0.0, 1.0)
        dn = np.clip((t_end - t_arr) / (t_end - t_peak), 0.0, 1.0)
        return peak * np.minimum(up, dn) * (t_arr <= t_end)

    def trap_hold(t_arr, peak, t_up, t_hold_end, t_down_end):
        p = np.zeros_like(t_arr)
        m1 = t_arr <= t_up
        m2 = (t_arr > t_up) & (t_arr <= t_hold_end)
        m3 = (t_arr > t_hold_end) & (t_arr <= t_down_end)
        p[m1] = peak * (t_arr[m1] / t_up)
        p[m2] = peak
        p[m3] = peak * (1.0 - (t_arr[m3] - t_hold_end) / (t_down_end - t_hold_end))
        return p

    return [
        # Calibration (constant-rate ramps, zero preload)
        {"trajectory_id": "fem_cal_ramp_01", "split": "cal", "domain": "id_ramp",
         "p_true": tri_ramp(t, 8.0, 1.70, 3.40), "p_warmup": None},
        {"trajectory_id": "fem_cal_ramp_02", "split": "cal", "domain": "id_ramp",
         "p_true": tri_ramp(t, 5.5, 1.00, 2.00) + tri_ramp(np.maximum(0.0, t - 2.00), 7.0, 0.70, 1.40), "p_warmup": None},
        # Held-out ID constant-rate ramps
        {"trajectory_id": "fem_id_ramp_01", "split": "test_id_ramp", "domain": "id_ramp",
         "p_true": tri_ramp(t, 6.8, 1.50, 3.00), "p_warmup": None},
        {"trajectory_id": "fem_id_ramp_02", "split": "test_id_ramp", "domain": "id_ramp",
         "p_true": tri_ramp(t, 9.2, 1.72, 3.44), "p_warmup": None},
        # OOD 1: Quasi-static slow loading (~0.25x rate)
        {"trajectory_id": "fem_ood_quasistatic_01", "split": "test_ood_quasistatic", "domain": "ood_quasistatic",
         "p_true": 3.5 * (t / T), "p_warmup": None},
        {"trajectory_id": "fem_ood_quasistatic_02", "split": "test_ood_quasistatic", "domain": "ood_quasistatic",
         "p_true": 2.8 * np.sin(0.5 * np.pi * t / T), "p_warmup": None},
        # OOD 2: Fast dynamic ramp / cyclic loading (~4x-5x rate)
        {"trajectory_id": "fem_ood_fast_ramp_01", "split": "test_ood_fast_ramp", "domain": "ood_fast_ramp",
         "p_true": 4.5 * (1.0 - np.cos(2.0 * np.pi * t / 0.70)) * (t <= 2.80), "p_warmup": None},
        {"trajectory_id": "fem_ood_fast_ramp_02", "split": "test_ood_fast_ramp", "domain": "ood_fast_ramp",
         "p_true": tri_ramp(t, 10.0, 0.35, 0.70) + tri_ramp(np.maximum(0.0, t - 1.20), 9.5, 0.35, 0.70), "p_warmup": None},
        # OOD 3: Sharp step-and-hold stress relaxation
        {"trajectory_id": "fem_ood_step_hold_01", "split": "test_ood_step_hold", "domain": "ood_step_hold",
         "p_true": trap_hold(t, 8.5, 0.15, 2.75, 2.95), "p_warmup": None},
        {"trajectory_id": "fem_ood_step_hold_02", "split": "test_ood_step_hold", "domain": "ood_step_hold",
         "p_true": trap_hold(t, 4.5, 0.10, 1.40, 1.50) + trap_hold(np.maximum(0.0, t - 1.50), 9.0, 0.15, 1.45, 1.65), "p_warmup": None},
        # OOD 4: Non-zero initial preload + active 3D internal deviatoric stress q_m(0) != 0
        {"trajectory_id": "fem_ood_preload_01", "split": "test_ood_preload", "domain": "ood_preload_history",
         "p_true": 3.0 + 4.5 * np.sin(np.pi * t / T) ** 2, "p_warmup": np.linspace(0.0, 3.0, 16)},
        {"trajectory_id": "fem_ood_preload_02", "split": "test_ood_preload", "domain": "ood_preload_history",
         "p_true": 4.0 + 4.0 * np.sin(2.0 * np.pi * t / T) ** 2 * np.exp(-0.2 * t),
         "p_warmup": np.concatenate([np.linspace(0.0, 6.0, 12), np.linspace(6.0, 4.0, 12)])},
    ]


def main():
    t_all = time.perf_counter()
    os.makedirs(FEM_DATA_DIR, exist_ok=True)
    dt = 0.05
    n_steps = 70
    print("=== P62 Stage 1 Step 3: 3D Deviatoric-Prony Viscoelastic FEM (scikit-fem 12.0.2) ===")

    t_asm0 = time.perf_counter()
    model = build_3d_elastomer_model()
    t_asm = time.perf_counter() - t_asm0
    mesh, basis = model["mesh"], model["basis"]

    suite = build_trajectory_suite(dt=dt, n_steps=n_steps)
    sim_results = {}
    t_sim0 = time.perf_counter()
    for item in suite:
        tid = item["trajectory_id"]
        sim = simulate_3d_fem_trajectory(model, item["p_true"], dt=dt, p_warmup=item["p_warmup"])
        sim_results[tid] = sim
        np.savez_compressed(
            os.path.join(FEM_DATA_DIR, f"{tid}.npz"),
            t_sec=np.arange(n_steps, dtype=np.float64) * dt,
            p_true=sim["p_true"],
            Y_channels=sim["Y_hist"],
            U_hist=sim["U_hist"],
            u_init=sim["u_init"],
            r_init=sim["r_init"],
            q_init=sim["q_init"],
            dev_init=sim["dev_init"],
        )
    t_sim = time.perf_counter() - t_sim0
    print(f"[FEM_SIM] 12 3D Hex8 trajectories ({n_steps} steps each) finished in {t_sim:.2f}s")

    manifest = {
        "skfem_version": sf.__version__,
        "domain_mm": [20.0, 20.0, 8.0],
        "mesh_grid": [8, 8, 4],
        "element_type": "Hex8 (ElementVector(ElementHex1))",
        "n_nodes": int(mesh.nvertices),
        "n_elements": int(mesh.nelements),
        "n_total_dofs": int(basis.N),
        "n_free_dofs": int(len(model["free_dofs"])),
        "dt_sec": dt,
        "n_steps": n_steps,
        "material": {
            "E0_mpa": model["E0"],
            "nu": model["nu"],
            "G0_mpa": model["G0"],
            "K0_mpa": model["K0"],
            "prony_deviatoric_g_inf": model["g_inf"],
            "prony_deviatoric_g_modes": model["g_modes"],
            "prony_deviatoric_tau_modes_sec": model["tau_modes"],
            "footprint": {"type": "gaussian", "cx": 10.0, "cy": 10.0, "sigma": 4.5, "fp_area_mm2": model["fp_area"]},
        },
        "channel_names": ["ch0_disp_center_mm", "ch1_disp_offcenter_mm", "ch2_bot_stress_zz_mpa", "ch3_mid_strain_xx"],
        "readout_indices": {
            "node_center": model["node_center"],
            "node_off": model["node_off"],
            "dof_uz_center": model["dof_uz_center"],
            "dof_uz_off": model["dof_uz_off"],
            "bot_elem_idx": model["bot_elem_idx"].tolist(),
            "mid_elem_idx": model["mid_elem_idx"].tolist(),
        },
        "trajectories": [
            {
                "trajectory_id": it["trajectory_id"],
                "split": it["split"],
                "domain": it["domain"],
                "has_preload_warmup": it["p_warmup"] is not None,
                "npz_path": os.path.join("fem_3d_data", f"{it['trajectory_id']}.npz").replace("\\", "/"),
            }
            for it in suite
        ],
    }
    with open(os.path.join(STAGE1_DIR, "fem_3d_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Calibrate strictly on the 2 constant-rate calibration trajectories
    rdyn_taus = [0.15, 0.45, 1.20, 3.50, 10.0]
    cal_items = [it for it in suite if it["split"] == "cal"]
    p_cal_list = [sim_results[it["trajectory_id"]]["p_true"] for it in cal_items]
    fitted_channels = []
    delta_per_channel = []
    for c_idx in range(4):
        y_cal_list = [sim_results[it["trajectory_id"]]["Y_hist"][c_idx] for it in cal_items]
        fit_c = fit_prony_channel_lp(p_cal_list, y_cal_list, dt=dt, taus=rdyn_taus, l1_reg=1e-7, include_bias=True)
        cal_span = float(np.max(np.concatenate(y_cal_list)) - np.min(np.concatenate(y_cal_list)))
        delta_c = max(5.0 * fit_c["r_inf_fit"], 5e-3 * cal_span)
        fitted_channels.append({
            "channel_name": manifest["channel_names"][c_idx],
            "g0": fit_c["g0"],
            "g_pos": fit_c["g_pos"].tolist(),
            "g_neg": fit_c["g_neg"].tolist(),
            "g_signed": fit_c["g_signed"].tolist(),
            "bias": fit_c["bias"],
            "r_inf_cal_fit": fit_c["r_inf_fit"],
            "delta_cert": delta_c,
        })
        delta_per_channel.append(delta_c)

    # Solve BOTH Direct Prony Inverse (z0=0) AND R-DynInv (unknown z0 in [0, 12], full horizon) on all 10 held-out test trajectories
    t_inv0 = time.perf_counter()
    solutions = []
    for it in suite:
        if it["split"] == "cal":
            continue
        tid = it["trajectory_id"]
        Y_meas = sim_results[tid]["Y_hist"]
        dres = direct_prony_inverse_filter(Y_meas, dt=dt, taus=rdyn_taus, channels=fitted_channels)
        rres = solve_r_dyn_inv_enclosure_lp(
            y_meas=Y_meas,
            dt=dt,
            taus=rdyn_taus,
            channels=fitted_channels,
            delta_per_channel=delta_per_channel,
            p_bounds=(0.0, 15.0),
            z0_bounds=(0.0, 12.0),
            allow_abstain=True,
            causal_window=None,  # Exact full-horizon sparse state-space LP
        )
        sol_rel = os.path.join("fem_3d_data", f"{tid}_sol.npz").replace("\\", "/")
        np.savez_compressed(
            os.path.join(STAGE1_DIR, sol_rel),
            direct_p_hat=dres["p_hat"],
            rdyn_p_hat=rres["p_hat"],
            rdyn_z0_hat=rres["z0_hat"],
            rdyn_p_lb=rres["p_lb"],
            rdyn_p_ub=rres["p_ub"],
        )
        solutions.append({
            "trajectory_id": tid,
            "split": it["split"],
            "domain": it["domain"],
            "sol_npz_path": sol_rel,
            "direct_inv": {"spectral_radius": dres["spectral_radius"], "diverged": dres["diverged"]},
            "r_dyn_inv": {
                "abstained": rres["abstained"],
                "max_delta_ratio": rres["max_delta_ratio"],
                "r_star": rres["r_star"],
                "r_star_lp": rres["r_star_lp"],
                "lp_primal_slack": rres["lp_primal_slack"],
                "n_lp_solved": rres["n_lp_solved"],
            },
        })
        print(
            f"  [FEM SOL] {tid:24s} ({it['split']:20s}) | "
            f"abstained={rres['abstained']} | width={float(np.nanmean(rres['p_ub'] - rres['p_lb'])):.4f} N"
        )

    t_inv = time.perf_counter() - t_inv0
    t_total = time.perf_counter() - t_all
    with open(os.path.join(STAGE1_DIR, "fem_3d_solutions.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "rdyninv_taus": rdyn_taus,
                "calibration_trajectories": [it["trajectory_id"] for it in cal_items],
                "p_bounds": [0.0, 15.0],
                "z0_bounds": [0.0, 12.0],
                "fitted_channels": fitted_channels,
                "delta_per_channel": delta_per_channel,
                "timing_sec": {
                    "fem_assembly_sec": round(t_asm, 4),
                    "fem_simulation_12traj_sec": round(t_sim, 4),
                    "rdyninv_enclosure_10traj_sec": round(t_inv, 4),
                    "total_sec": round(t_total, 4),
                },
                "solutions": solutions,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[DONE] Stage 1 Step 3 3D FEM solver finished in {t_total:.2f}s")


if __name__ == "__main__":
    main()
