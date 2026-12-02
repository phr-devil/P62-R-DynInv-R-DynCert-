"""
P62 Stage 1 Prep — 3D Deviatoric-Prony Viscoelastic Continuum FEM Prototype
using Python 3.12 + scikit-fem 12.0.2.

Physics & Discretization:
- Domain: 3D soft elastomer tactile pad Omega = [0, 20] x [0, 20] x [0, 8] mm^3.
- Elements: 3D trilinear Hexahedra (MeshHex + ElementVector(ElementHex1)), 8 x 8 x 4 = 256 elements,
  405 nodes, 1215 displacement DOFs (bottom face z=0 clamped -> 972 free DOFs).
- Constitutive law: Isotropic 3D linear viscoelastic elastomer with purely elastic bulk modulus K0
  and 2-mode Prony deviatoric shear relaxation modulus:
      G(t) = G0 * (g_inf + sum_{m=1..2} g_m * exp(-t / tau_m))
  producing genuine 3D non-separable viscoelastic stress redistribution & creep.
- Time integration: Exact exponential midpoint/ZOH recurrence for deviatoric internal stresses q_m.
- Load: Localized Gaussian normal traction on top face z=8 mm normalized to exact resultant force p(t) [N].
- Calibration & Inversion:
  Calibrates R-DynInv signed Prony operator strictly on the 2 constant-rate calibration trajectories,
  then computes certified outer enclosures [p_lb, p_ub] on 8 held-out trajectories (ID + 3 OOD regimes).

Physical Isolation Notice:
- Independent continuum equilibrium re-verification, quadrature stress/channel recomputation,
  and outer-enclosure violation auditing are performed strictly in `src/verify_fem_enclosure.py`.
"""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse.linalg import splu
import skfem as sf
from skfem import BilinearForm, LinearForm
from skfem.helpers import ddot, div, eye, sym_grad, trace
from skfem.models.elasticity import lame_parameters

from r_dyn_inv_solver import fit_prony_channel_lp, solve_r_dyn_inv_enclosure_lp

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = str(REPO_ROOT / "runs" / "stage1_prep")
FEM_DATA_DIR = os.path.join(RUN_DIR, "fem_3d_data")


# ==============================================================================
# 3D Deviatoric / Volumetric Weak Forms (scikit-fem 12.0.2)
# ==============================================================================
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
    # Domain [0, 20] x [0, 20] x [0, 8] mm^3, 8 x 8 x 4 Hex8 mesh
    xs = np.linspace(0.0, 20.0, 9)
    ys = np.linspace(0.0, 20.0, 9)
    zs = np.linspace(0.0, 8.0, 5)
    mesh = sf.MeshHex.init_tensor(xs, ys, zs)
    elem = sf.ElementVector(sf.ElementHex1())
    basis = sf.Basis(mesh, elem)

    # Material: Soft silicone elastomer (E0 = 1.2 MPa, nu = 0.40)
    E0 = 1.20
    nu = 0.40
    lam0, mu0 = lame_parameters(E0, nu)
    G0 = mu0
    K0 = lam0 + (2.0 / 3.0) * mu0

    # 2-mode deviatoric Prony series: g_inf + g1 + g2 = 1.0
    g_inf = 0.50
    g_modes = [0.30, 0.20]
    tau_modes = [0.35, 2.50]

    K_vol = sf.asm(a_volumetric, basis, K0=K0).tocsc()
    K_dev = sf.asm(a_deviatoric, basis, G0=G0).tocsc()

    # Unit resultant normal load vector f_unit on top face z = 8 mm (direction -z)
    top_facets = mesh.facets_satisfying(lambda x: np.isclose(x[2], 8.0))
    fbasis_top = sf.FacetBasis(mesh, elem, facets=top_facets)

    # Compute exact area integral of Gaussian footprint on top face via quadrature
    @sf.Functional
    def footprint_integral(w):
        return gaussian_footprint(w.x[0], w.x[1])

    fp_area = float(footprint_integral.assemble(fbasis_top))

    @LinearForm
    def l_unit_normal_load(v, w):
        psi = gaussian_footprint(w.x[0], w.x[1]) / fp_area
        return -psi * v[2]

    f_unit = sf.asm(l_unit_normal_load, fbasis_top)

    # Clamped bottom face z = 0
    bot_dofs = basis.get_dofs(lambda x: np.isclose(x[2], 0.0)).all()
    free_dofs = basis.complement_dofs(bot_dofs)

    # Identify sensor readout locations/elements
    # Node indices: top-center (10, 10, 8) and top-offcenter (15, 10, 8)
    coords = mesh.p  # shape (3, nvertices)
    node_center = int(np.argmin(np.linalg.norm(coords - np.array([[10.0], [10.0], [8.0]]), axis=0)))
    node_off = int(np.argmin(np.linalg.norm(coords - np.array([[15.0], [10.0], [8.0]]), axis=0)))
    dof_uz_center = int(basis.nodal_dofs[2, node_center])
    dof_uz_off = int(basis.nodal_dofs[2, node_off])

    # Bottom-layer elements (centroid z < 2.0 mm, central 4x4 region x,y in [5, 15])
    elem_centers = coords[:, mesh.t].mean(axis=1)  # (3, nelems)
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
        "G0": float(G0),
        "K0": float(K0),
        "g_inf": g_inf,
        "g_modes": g_modes,
        "tau_modes": tau_modes,
        "K_vol": K_vol,
        "K_dev": K_dev,
        "f_unit": f_unit,
        "bot_dofs": bot_dofs,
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
    """
    Extract 4 physical 3D continuum sensor channels from displacement vector u
    and quadrature-point deviatoric internal stresses q_qp_list[m] (shape: (3, 3, nelems, nqp)):
      ch0: top-center vertical indentation -u_z [mm]
      ch1: top-offcenter vertical indentation -u_z [mm]
      ch2: bottom-central mean compressive Cauchy stress -sigma_zz [MPa]
      ch3: core-central mean lateral tensile strain eps_xx [dimensionless]
    """
    basis = model["basis"]
    K0 = model["K0"]
    G0 = model["G0"]
    g_inf = model["g_inf"]

    ch0 = float(-u[model["dof_uz_center"]])
    ch1 = float(-u[model["dof_uz_off"]])

    # Evaluate 3D strain tensor at Gauss quadrature points: grad(u) -> shape (3, 3, nelems, nqp)
    uh = basis.interpolate(u)
    gu = uh.grad
    eps = 0.5 * (gu + np.swapaxes(gu, 0, 1))
    tr_eps = eps[0, 0] + eps[1, 1] + eps[2, 2]  # (nelems, nqp)

    # Deviatoric strain e_zz = eps_zz - tr_eps / 3
    e_zz = eps[2, 2] - tr_eps / 3.0
    q_zz_sum = sum(q[2, 2] for q in q_qp_list)
    sigma_zz = K0 * tr_eps + 2.0 * G0 * g_inf * e_zz + q_zz_sum  # (nelems, nqp)

    dx = basis.dx  # (nelems, nqp) quadrature weights
    bot_idx = model["bot_elem_idx"]
    mid_idx = model["mid_elem_idx"]

    ch2 = float(-np.sum(sigma_zz[bot_idx] * dx[bot_idx]) / np.sum(dx[bot_idx]))
    ch3 = float(np.sum(eps[0, 0][mid_idx] * dx[mid_idx]) / np.sum(dx[mid_idx]))
    return np.array([ch0, ch1, ch2, ch3], dtype=np.float64)


def simulate_3d_fem_trajectory(
    model: Dict,
    p_profile: np.ndarray,
    dt: float,
    p_warmup: np.ndarray = None,
) -> Dict[str, object]:
    """
    Step the 3D Deviatoric-Prony Viscoelastic Continuum FEM through optional warm-up
    (to generate physically consistent nonzero preload/hereditary history at t=0)
    followed by the recorded trajectory p_profile.
    """
    basis = model["basis"]
    K_vol = model["K_vol"]
    K_dev = model["K_dev"]
    f_unit = model["f_unit"]
    free = model["free_dofs"]
    G0 = model["G0"]
    g_inf = model["g_inf"]
    g_modes = model["g_modes"]
    tau_modes = model["tau_modes"]
    m_modes = len(g_modes)

    betas = [float(np.exp(-dt / tau)) for tau in tau_modes]
    gammas = [float((1.0 - b) / (dt / tau)) for b, tau in zip(betas, tau_modes)]
    g_eff = g_inf + sum(g * gam for g, gam in zip(g_modes, gammas))

    K_eff = (K_vol + g_eff * K_dev).tocsc()
    K_eff_ff = K_eff[free, :][:, free].tocsc()
    lu = splu(K_eff_ff)

    n_dofs = basis.N
    nelems = model["mesh"].nelements
    nqp = basis.dx.shape[1]

    u_prev = np.zeros(n_dofs, dtype=np.float64)
    r_prev = [np.zeros(n_dofs, dtype=np.float64) for _ in range(m_modes)]
    q_prev = [np.zeros((3, 3, nelems, nqp), dtype=np.float64) for _ in range(m_modes)]
    dev_prev = np.zeros((3, 3, nelems, nqp), dtype=np.float64)

    def step_once(p_val: float):
        nonlocal u_prev, r_prev, q_prev, dev_prev
        f_ext = p_val * f_unit
        rhs = f_ext.copy()
        for m in range(m_modes):
            rhs += g_modes[m] * gammas[m] * (K_dev @ u_prev) - betas[m] * r_prev[m]
        u_new = np.zeros(n_dofs, dtype=np.float64)
        u_new[free] = lu.solve(rhs[free])

        du = u_new - u_prev
        Kdev_du = K_dev @ du
        for m in range(m_modes):
            r_prev[m] = betas[m] * r_prev[m] + g_modes[m] * gammas[m] * Kdev_du

        # Exact quadrature-point deviatoric stress update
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

    # Optional pre-compression warm-up to establish physical preload history prior to t=0
    if p_warmup is not None and len(p_warmup) > 0:
        for pw in p_warmup:
            step_once(float(pw))

    # Snapshot exact physical initial state just before k=0 (for independent equilibrium verifier)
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


def build_trajectory_suite(dt: float = 0.05, n_steps: int = 80) -> List[Dict[str, object]]:
    t = np.arange(n_steps) * dt  # 0 .. 3.95 s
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

    suite = [
        # Calibration split (constant-rate standard ramps, zero preload)
        {
            "trajectory_id": "fem_cal_const_rate_01",
            "split": "cal",
            "domain": "id_constant_rate",
            "p_true": tri_ramp(t, peak=8.0, t_peak=1.95, t_end=3.90),
            "p_warmup": None,
        },
        {
            "trajectory_id": "fem_cal_const_rate_02",
            "split": "cal",
            "domain": "id_constant_rate",
            "p_true": tri_ramp(t, peak=5.0, t_peak=1.25, t_end=2.50) + tri_ramp(np.maximum(0.0, t - 2.50), peak=6.5, t_peak=0.70, t_end=1.40),
            "p_warmup": None,
        },
        # Held-out ID constant-rate test split
        {
            "trajectory_id": "fem_id_const_rate_03",
            "split": "test_id",
            "domain": "id_constant_rate",
            "p_true": tri_ramp(t, peak=6.8, t_peak=1.70, t_end=3.40),
            "p_warmup": None,
        },
        {
            "trajectory_id": "fem_id_const_rate_04",
            "split": "test_id",
            "domain": "id_constant_rate",
            "p_true": tri_ramp(t, peak=9.2, t_peak=2.10, t_end=3.95),
            "p_warmup": None,
        },
        # OOD 1: Fast variable-rate cyclic loading (~4x-5x faster loading rate)
        {
            "trajectory_id": "fem_ood_fast_rate_01",
            "split": "test_ood_variable_rate",
            "domain": "ood_variable_rate",
            "p_true": 4.5 * (1.0 - np.cos(2.0 * np.pi * t / 0.80)) * (t <= 3.20),
            "p_warmup": None,
        },
        {
            "trajectory_id": "fem_ood_fast_rate_02",
            "split": "test_ood_variable_rate",
            "domain": "ood_variable_rate",
            "p_true": tri_ramp(t, peak=10.0, t_peak=0.45, t_end=0.90) + tri_ramp(np.maximum(0.0, t - 1.40), peak=9.5, t_peak=0.40, t_end=0.80),
            "p_warmup": None,
        },
        # OOD 2: Long constant-load hold / viscoelastic creep-relaxation
        {
            "trajectory_id": "fem_ood_hold_relax_01",
            "split": "test_ood_hold_relaxation",
            "domain": "ood_hold_relaxation",
            "p_true": trap_hold(t, peak=8.5, t_up=0.40, t_hold_end=3.10, t_down_end=3.55),
            "p_warmup": None,
        },
        {
            "trajectory_id": "fem_ood_hold_relax_02",
            "split": "test_ood_hold_relaxation",
            "domain": "ood_hold_relaxation",
            "p_true": trap_hold(t, peak=4.5, t_up=0.30, t_hold_end=1.60, t_down_end=1.80) + trap_hold(np.maximum(0.0, t - 1.80), peak=9.0, t_up=0.30, t_hold_end=1.60, t_down_end=2.00),
            "p_warmup": None,
        },
        # OOD 3: Non-zero initial preload & active viscoelastic internal stress history at t=0
        {
            "trajectory_id": "fem_ood_preload_hist_01",
            "split": "test_ood_preload_history",
            "domain": "ood_preload_history",
            "p_true": 3.0 + 4.5 * np.sin(np.pi * t / T) ** 2,
            "p_warmup": np.linspace(0.0, 3.0, 16),  # ramp to 3 N just before t=0 -> active q_m(0) != 0
        },
        {
            "trajectory_id": "fem_ood_preload_hist_02",
            "split": "test_ood_preload_history",
            "domain": "ood_preload_history",
            "p_true": 4.0 + 4.0 * np.sin(2.0 * np.pi * t / T) ** 2 * np.exp(-0.2 * t),
            "p_warmup": np.concatenate([np.linspace(0.0, 6.0, 12), np.linspace(6.0, 4.0, 12)]),
        },
    ]
    return suite


def main():
    t_all = time.perf_counter()
    os.makedirs(FEM_DATA_DIR, exist_ok=True)

    dt = 0.05
    n_steps = 80
    print("=== P62 Stage 1 Prep: 3D Deviatoric-Prony Viscoelastic FEM (scikit-fem 12.0.2) ===")

    t_asm0 = time.perf_counter()
    model = build_3d_elastomer_model()
    t_asm = time.perf_counter() - t_asm0
    mesh = model["mesh"]
    basis = model["basis"]
    print(
        f"[MESH] Element=Hex8 (ElementVector(ElementHex1)) | nodes={mesh.nvertices} | "
        f"elements={mesh.nelements} | total_dofs={basis.N} | free_dofs={len(model['free_dofs'])} | "
        f"dt={dt}s | assembly_time={t_asm:.3f}s"
    )

    # 1. Simulate all 10 independent 3D FEM trajectories
    suite = build_trajectory_suite(dt=dt, n_steps=n_steps)
    sim_results = {}
    t_sim0 = time.perf_counter()
    for item in suite:
        tid = item["trajectory_id"]
        sim = simulate_3d_fem_trajectory(model, item["p_true"], dt=dt, p_warmup=item["p_warmup"])
        sim_results[tid] = sim
        npz_path = os.path.join(FEM_DATA_DIR, f"{tid}.npz")
        np.savez_compressed(
            npz_path,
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
    print(f"[FEM_SIM] Simulated {len(suite)} 3D trajectories ({n_steps} steps each) in {t_sim:.3f}s")

    # Save FEM manifest for completely independent verifier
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
        "channel_names": [
            "ch0_disp_center_mm",
            "ch1_disp_offcenter_mm",
            "ch2_bot_stress_zz_mpa",
            "ch3_mid_strain_xx",
        ],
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
                "trajectory_id": item["trajectory_id"],
                "split": item["split"],
                "domain": item["domain"],
                "has_preload_warmup": item["p_warmup"] is not None,
                "npz_path": os.path.join("fem_3d_data", f"{item['trajectory_id']}.npz").replace("\\", "/"),
            }
            for item in suite
        ],
    }
    manifest_path = os.path.join(RUN_DIR, "fem_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # 2. Calibrate R-DynInv strictly on the 2 constant-rate calibration trajectories (ZERO test peeking!)
    #    Use a 5-mode log-spaced Prony relaxation basis to represent 3D continuum creep/redistribution
    rdyn_taus = [0.15, 0.45, 1.20, 3.50, 10.0]
    cal_items = [it for it in suite if it["split"] == "cal"]
    p_cal_list = [sim_results[it["trajectory_id"]]["p_true"] for it in cal_items]

    fitted_channels = []
    delta_per_channel = []
    for c_idx in range(4):
        y_cal_list = [sim_results[it["trajectory_id"]]["Y_hist"][c_idx] for it in cal_items]
        fit_c = fit_prony_channel_lp(
            p_list=p_cal_list,
            y_list=y_cal_list,
            dt=dt,
            taus=rdyn_taus,
            l1_reg=1e-7,
            include_bias=True,
        )
        # Certified channel envelope set strictly from calibration fit residual + 0.5% cal full-scale safety margin
        y_concat = np.concatenate(y_cal_list)
        cal_span = float(np.max(y_concat) - np.min(y_concat))
        delta_c = max(5.0 * fit_c["r_inf_fit"], 5e-3 * cal_span)
        fitted_channels.append({
            "channel_name": manifest["channel_names"][c_idx],
            "g0": fit_c["g0"],
            "g_pos": fit_c["g_pos"].tolist(),
            "g_neg": fit_c["g_neg"].tolist(),
            "g_signed": fit_c["g_signed"].tolist(),
            "bias": fit_c["bias"],
            "r_inf_cal_fit": fit_c["r_inf_fit"],
            "cal_span": cal_span,
            "delta_cert": delta_c,
        })
        delta_per_channel.append(delta_c)
        print(
            f"  [CAL Ch{c_idx}] {manifest['channel_names'][c_idx]:22s} | "
            f"r_inf_cal={fit_c['r_inf_fit']:.3e} | delta_cert={delta_c:.3e} | "
            f"g0={fit_c['g0']:.4e} | sum(g_pos)={np.sum(fit_c['g_pos']):.4e} | sum(g_neg)={np.sum(fit_c['g_neg']):.4e}"
        )

    # 3. Solve R-DynInv certified outer enclosures on all 8 held-out trajectories
    t_inv0 = time.perf_counter()
    solutions = []
    for item in suite:
        if item["split"] == "cal":
            continue
        tid = item["trajectory_id"]
        Y_meas = sim_results[tid]["Y_hist"]
        # Unknown initial hereditary state z0 allowed in [0, 12 N] for ALL test trajectories (uniform, no oracle!)
        sol = solve_r_dyn_inv_enclosure_lp(
            y_meas=Y_meas,
            dt=dt,
            taus=rdyn_taus,
            channels=fitted_channels,
            delta_per_channel=delta_per_channel,
            p_bounds=(0.0, 15.0),
            z0_bounds=(0.0, 12.0),
        )
        sol_npz = os.path.join(FEM_DATA_DIR, f"{tid}_rdyninv_sol.npz")
        np.savez_compressed(
            sol_npz,
            p_hat=sol["p_hat"],
            z0_hat=sol["z0_hat"],
            p_lb=sol["p_lb"],
            p_ub=sol["p_ub"],
        )
        solutions.append({
            "trajectory_id": tid,
            "split": item["split"],
            "domain": item["domain"],
            "r_star": sol["r_star"],
            "r_star_lp": sol["r_star_lp"],
            "lp_primal_slack": sol["lp_primal_slack"],
            "n_lp_solved": sol["n_lp_solved"],
            "sol_npz_path": os.path.join("fem_3d_data", f"{tid}_rdyninv_sol.npz").replace("\\", "/"),
        })
        print(
            f"  [R-DynInv] {tid:26s} ({item['split']:24s}) | "
            f"r_star={sol['r_star']:.3e} | lp_solved={sol['n_lp_solved']} | "
            f"mean_width={float(np.mean(sol['p_ub'] - sol['p_lb'])):.4f} N"
        )

    t_inv = time.perf_counter() - t_inv0
    t_total = time.perf_counter() - t_all

    sol_meta = {
        "rdyninv_taus": rdyn_taus,
        "calibration_trajectories": [it["trajectory_id"] for it in cal_items],
        "p_bounds": [0.0, 15.0],
        "z0_bounds": [0.0, 12.0],
        "fitted_channels": fitted_channels,
        "delta_per_channel": delta_per_channel,
        "timing_sec": {
            "fem_assembly_sec": round(t_asm, 4),
            "fem_simulation_10traj_sec": round(t_sim, 4),
            "rdyninv_enclosure_8traj_sec": round(t_inv, 4),
            "total_sec": round(t_total, 4),
        },
        "solutions": solutions,
    }
    sol_meta_path = os.path.join(RUN_DIR, "fem_rdyninv_solutions.json")
    with open(sol_meta_path, "w", encoding="utf-8") as f:
        json.dump(sol_meta, f, indent=2, ensure_ascii=False)

    print(
        f"\n[DONE] 3D FEM + R-DynInv prototype complete in {t_total:.3f}s "
        f"(FEM sim={t_sim:.3f}s, R-DynInv LPs={t_inv:.3f}s) -> {sol_meta_path}"
    )


if __name__ == "__main__":
    main()
