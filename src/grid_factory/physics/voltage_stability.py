"""Static voltage stability: Jacobian eigenanalysis, L-index, FVSI, PV (CPF) and QV curves."""

from __future__ import annotations

import math

import numpy as np
import pandapower as pp
import scipy.linalg as sla
from pydantic import BaseModel, Field

from grid_factory.core.adapters import to_pandapower, use_numba
from grid_factory.core.schema import GridModel
from grid_factory.physics.power_flow import _solve_pp_with_fallback


class JacobianStabilityResult(BaseModel):
    converged: bool
    sigma_min_jacobian: float = 0.0
    min_eig_reduced_q_jac: float = 0.0
    condition_number: float = float("inf")
    weakest_buses: list[int] = Field(default_factory=list)
    bus_participation_factors: dict[int, float] = Field(default_factory=dict)


class VoltageIndexResult(BaseModel):
    converged: bool
    max_l_index: float = 0.0
    critical_load_bus: int | None = None
    l_index_by_bus: dict[int, float] = Field(default_factory=dict)
    max_fvsi: float = 0.0
    critical_line_id: int | None = None
    fvsi_by_line: dict[int, float] = Field(default_factory=dict)


class PVCurveResult(BaseModel):
    converged: bool
    lambda_max: float = 1.0
    base_load_p_mw: float = 0.0
    loadability_margin_mw: float = 0.0
    critical_bus: int | None = None
    monitor_bus: int | None = None
    lambdas: list[float] = Field(default_factory=list)
    monitor_vm_pu: list[float] = Field(default_factory=list)
    min_vm_pu: list[float] = Field(default_factory=list)


class QVCurveResult(BaseModel):
    """QV curve at a single bus using standard WECC sign convention.

    `q_demand_mvar[k]` stores the fictitious synchronous condenser reactive injection
    `Q_cond` (MVAr) required to maintain `bus_id` at `vm_pu[k]`. Negative values on
    the lower-voltage side (`v <= base_v`) indicate reactive margin available; the
    curve trough (`dQ/dV = 0` nose) gives `q_margin_mvar = max(0.0, -min(Q_cond))`.
    """

    converged: bool
    bus_id: int
    vm_pu: list[float] = Field(default_factory=list)
    q_demand_mvar: list[float] = Field(default_factory=list)
    q_margin_mvar: float = 0.0
    v_critical_pu: float = 1.0


def _build_internal_to_bus_id_map(net: pp.pandapowerNet) -> dict[int, int]:
    """Map internal _ppc bus indices back to original pandapower bus indices."""
    lookup = net._pd2ppc_lookups["bus"]
    inv: dict[int, int] = {}
    for bus_idx in net.bus.index:
        b = int(bus_idx)
        if b < len(lookup):
            ppc_idx = int(lookup[b])
            if ppc_idx >= 0 and ppc_idx not in inv:
                inv[ppc_idx] = b
    return inv


def compute_jacobian_stability(grid: GridModel) -> JacobianStabilityResult:
    """Compute smallest singular value of polar AC Jacobian and reduced Q-V Jacobian eigenmode."""
    net = to_pandapower(grid)
    ok, _method, _err = _solve_pp_with_fallback(net, enforce_q_lims=False)
    if not ok or not hasattr(net, "_ppc") or "internal" not in net._ppc:
        return JacobianStabilityResult(converged=False)

    internal = net._ppc["internal"]
    j_sparse = internal.get("J")
    if j_sparse is None or j_sparse.shape[0] == 0:
        return JacobianStabilityResult(converged=False)

    j_mat = j_sparse.toarray()
    sing_vals = np.linalg.svd(j_mat, compute_uv=False)
    sigma_min = float(sing_vals[-1])
    cond = float(sing_vals[0] / max(sing_vals[-1], 1e-12))

    pvpq = np.concatenate([internal["pv"], internal["pq"]]).astype(int)
    pq = internal["pq"].astype(int)
    n_pvpq = len(pvpq)
    n_pq = len(pq)
    inv_map = _build_internal_to_bus_id_map(net)

    min_eig_jr = sigma_min
    participation: dict[int, float] = {}
    weakest_buses: list[int] = []

    if n_pq > 0 and j_mat.shape[0] == n_pvpq + n_pq:
        j_pt = j_mat[:n_pvpq, :n_pvpq]
        j_pv = j_mat[:n_pvpq, n_pvpq:]
        j_qt = j_mat[n_pvpq:, :n_pvpq]
        j_qv = j_mat[n_pvpq:, n_pvpq:]
        try:
            j_r = j_qv - j_qt @ np.linalg.solve(j_pt, j_pv)
        except np.linalg.LinAlgError:
            j_r = j_qv - j_qt @ np.linalg.pinv(j_pt) @ j_pv

        eigvals, right_vecs = sla.eig(j_r)
        w_vals, left_vecs = sla.eig(j_r.T)
        order = np.argsort(np.real(eigvals))
        min_idx = int(order[0])
        min_eig_jr = float(np.real(eigvals[min_idx]))

        # Match left eigenvector to the same eigenvalue (closest conjugate).
        w_match = int(np.argmin(np.abs(w_vals - eigvals[min_idx])))
        u_k = right_vecs[:, min_idx]
        w_k = left_vecs[:, w_match]
        pf_raw = np.abs(np.real(u_k * np.conj(w_k)))
        pf_sum = float(np.sum(pf_raw))
        if pf_sum > 1e-12:
            pf_norm = pf_raw / pf_sum
        else:
            pf_norm = np.abs(u_k) ** 2 / max(float(np.sum(np.abs(u_k) ** 2)), 1e-12)

        for local_i, ppc_b in enumerate(pq):
            bid = inv_map.get(int(ppc_b))
            if bid is not None:
                participation[bid] = float(pf_norm[local_i])
        weakest_buses = [
            b for b, _ in sorted(participation.items(), key=lambda kv: kv[1], reverse=True)[:5]
        ]

    return JacobianStabilityResult(
        converged=True,
        sigma_min_jacobian=sigma_min,
        min_eig_reduced_q_jac=min_eig_jr,
        condition_number=cond,
        weakest_buses=weakest_buses,
        bus_participation_factors=participation,
    )


def compute_voltage_stability_indices(grid: GridModel) -> VoltageIndexResult:
    """Compute Kessel-Glavitsch L-index per load bus and FVSI per transmission line."""
    net = to_pandapower(grid)
    ok, _method, _err = _solve_pp_with_fallback(net, enforce_q_lims=False)
    if not ok or not hasattr(net, "_ppc") or "internal" not in net._ppc:
        return VoltageIndexResult(converged=False)

    internal = net._ppc["internal"]
    ybus = internal["Ybus"].toarray()
    v_complex = internal["V"]
    gen_idx = np.unique(np.concatenate([internal["ref"], internal["pv"]]).astype(int))
    load_idx = np.unique(internal["pq"].astype(int))
    inv_map = _build_internal_to_bus_id_map(net)

    l_index_by_bus: dict[int, float] = {}
    if len(load_idx) > 0 and len(gen_idx) > 0:
        y_ll = ybus[np.ix_(load_idx, load_idx)]
        y_lg = ybus[np.ix_(load_idx, gen_idx)]
        try:
            f_lg = -np.linalg.solve(y_ll, y_lg)
        except np.linalg.LinAlgError:
            f_lg = -np.linalg.pinv(y_ll) @ y_lg

        v_g = v_complex[gen_idx]
        v_eq = f_lg @ v_g
        for local_i, ppc_b in enumerate(load_idx):
            bid = inv_map.get(int(ppc_b))
            v_j = v_complex[ppc_b]
            if bid is None or abs(v_j) < 1e-6:
                continue
            l_val = float(abs(1.0 - v_eq[local_i] / v_j))
            if math.isfinite(l_val):
                l_index_by_bus[bid] = l_val

    max_l = max(l_index_by_bus.values(), default=0.0)
    crit_bus = max(l_index_by_bus, key=l_index_by_bus.get) if l_index_by_bus else None

    # Line Fast Voltage Stability Index: FVSI = 4 * Z^2 * Q_j / (V_i^2 * X)
    fvsi_by_line: dict[int, float] = {}
    bus_map = grid.bus_map()
    sn_mva = grid.sn_mva
    for ln in grid.lines:
        if not ln.in_service or ln.line_id not in net.res_line.index:
            continue
        vn_kv = bus_map[ln.from_bus].vn_kv
        z_base = (vn_kv * vn_kv) / sn_mva
        r_pu = (ln.r_ohm_per_km * ln.length_km / max(ln.parallel, 1)) / max(z_base, 1e-9)
        x_pu = (ln.x_ohm_per_km * ln.length_km / max(ln.parallel, 1)) / max(z_base, 1e-9)
        if abs(x_pu) < 1e-6:
            continue
        z_sq = r_pu * r_pu + x_pu * x_pu
        vi = float(net.res_bus.loc[ln.from_bus, "vm_pu"])
        vj = float(net.res_bus.loc[ln.to_bus, "vm_pu"])
        q_from_pu = float(net.res_line.loc[ln.line_id, "q_from_mvar"]) / sn_mva
        q_to_pu = float(net.res_line.loc[ln.line_id, "q_to_mvar"]) / sn_mva
        # Use receiving-end reactive demand magnitude (positive when reactive power flows into end).
        fvsi_ft = abs(4.0 * z_sq * (-q_to_pu) / max(vi * vi * x_pu, 1e-9)) if -q_to_pu > 0 else 0.0
        fvsi_tf = abs(4.0 * z_sq * (-q_from_pu) / max(vj * vj * x_pu, 1e-9)) if -q_from_pu > 0 else 0.0
        fvsi = max(fvsi_ft, fvsi_tf)
        if math.isfinite(fvsi):
            fvsi_by_line[ln.line_id] = float(fvsi)

    max_fvsi = max(fvsi_by_line.values(), default=0.0)
    crit_line = max(fvsi_by_line, key=fvsi_by_line.get) if fvsi_by_line else None

    return VoltageIndexResult(
        converged=True,
        max_l_index=max_l,
        critical_load_bus=crit_bus,
        l_index_by_bus=l_index_by_bus,
        max_fvsi=max_fvsi,
        critical_line_id=crit_line,
        fvsi_by_line=fvsi_by_line,
    )


def compute_pv_curve(
    grid: GridModel,
    max_lambda: float = 4.0,
    step_init: float = 0.15,
    min_step: float = 0.01,
    monitor_bus: int | None = None,
    enforce_q_lims: bool = False,
) -> PVCurveResult:
    """Trace PV loadability curve using adaptive continuation scaling of loads and active gen."""
    net = to_pandapower(grid)
    ok, _method, _err = _solve_pp_with_fallback(net, enforce_q_lims=enforce_q_lims)
    if not ok or len(net.load) == 0:
        return PVCurveResult(converged=False)

    base_load_p = net.load["p_mw"].to_numpy(copy=True)
    base_load_q = net.load["q_mvar"].to_numpy(copy=True)
    base_gen_p = net.gen["p_mw"].to_numpy(copy=True) if len(net.gen) > 0 else np.array([])
    base_sgen_p = net.sgen["p_mw"].to_numpy(copy=True) if len(net.sgen) > 0 else np.array([])
    total_base_load_mw = float(np.sum(base_load_p))

    base_vm = net.res_bus["vm_pu"].copy()
    chosen_bus = monitor_bus if monitor_bus is not None and monitor_bus in net.bus.index else int(base_vm.idxmin())

    lambdas = [1.0]
    monitor_vm = [float(base_vm.loc[chosen_bus])]
    min_vm = [float(base_vm.min())]
    last_vm = base_vm.copy()
    last_va = net.res_bus["va_degree"].copy()
    lam = 1.0
    step = step_init

    while lam < max_lambda and step >= min_step:
        cand_lam = min(lam + step, max_lambda)
        net.load["p_mw"] = base_load_p * cand_lam
        net.load["q_mvar"] = base_load_q * cand_lam
        if len(net.gen) > 0:
            net.gen["p_mw"] = base_gen_p * cand_lam
        if len(net.sgen) > 0:
            net.sgen["p_mw"] = base_sgen_p * cand_lam

        # Keep warm start from previous converged operating point.
        net.res_bus["vm_pu"] = last_vm
        net.res_bus["va_degree"] = last_va
        converged = False
        try:
            pp.runpp(
                net,
                algorithm="nr",
                init="results",
                enforce_q_lims=enforce_q_lims,
                numba=use_numba(),
                max_iteration=25,
                tolerance_mva=1e-6,
            )
            converged = bool(net.converged) and float(net.res_bus["vm_pu"].min()) > 0.35
        except Exception:
            converged = False

        if converged:
            lam = cand_lam
            last_vm = net.res_bus["vm_pu"].copy()
            last_va = net.res_bus["va_degree"].copy()
            lambdas.append(float(lam))
            monitor_vm.append(float(last_vm.loc[chosen_bus]))
            min_vm.append(float(last_vm.min()))
            if cand_lam >= max_lambda:
                break
        else:
            step *= 0.5

    # Critical bus: bus with largest voltage drop relative to base case.
    v_drop = base_vm - last_vm
    crit_bus = int(v_drop.idxmax()) if float(v_drop.max()) > 0 else int(last_vm.idxmin())

    return PVCurveResult(
        converged=True,
        lambda_max=float(lam),
        base_load_p_mw=total_base_load_mw,
        loadability_margin_mw=float((lam - 1.0) * total_base_load_mw),
        critical_bus=crit_bus,
        monitor_bus=chosen_bus,
        lambdas=lambdas,
        monitor_vm_pu=monitor_vm,
        min_vm_pu=min_vm,
    )


def compute_qv_curve(
    grid: GridModel,
    bus_id: int,
    v_min: float = 0.50,
    v_max: float = 1.15,
    n_points: int = 31,
) -> QVCurveResult:
    """Trace QV curve at `bus_id` via a zero-MW fictitious synchronous condenser."""
    net = to_pandapower(grid)
    if bus_id not in net.bus.index:
        return QVCurveResult(converged=False, bus_id=bus_id)

    ok, _method, _err = _solve_pp_with_fallback(net, enforce_q_lims=False)
    if not ok:
        return QVCurveResult(converged=False, bus_id=bus_id)

    base_v = float(net.res_bus.loc[bus_id, "vm_pu"])
    base_vm_vec = net.res_bus["vm_pu"].copy()
    base_va_vec = net.res_bus["va_degree"].copy()

    fict_idx = pp.create_gen(
        net,
        bus=bus_id,
        p_mw=0.0,
        vm_pu=base_v,
        min_q_mvar=-1e5,
        max_q_mvar=1e5,
        controllable=False,
        name="QV_Condenser",
    )

    n_down = max(int(round(n_points * 0.7)), 12)
    n_up = max(n_points - n_down + 1, 5)
    v_down = np.linspace(base_v, v_min, n_down)
    v_up = np.linspace(base_v, v_max, n_up)[1:]

    points: list[tuple[float, float]] = []

    # Downward sweep toward the dQ/dV = 0 nose point.
    net.res_bus["vm_pu"] = base_vm_vec
    net.res_bus["va_degree"] = base_va_vec
    prev_q: float | None = None
    down_steps = 0
    for v_set in v_down:
        net.gen.at[fict_idx, "vm_pu"] = float(v_set)
        try:
            pp.runpp(
                net,
                algorithm="nr",
                init="results",
                enforce_q_lims=False,
                numba=use_numba(),
                max_iteration=25,
                tolerance_mva=1e-7,
            )
        except Exception:
            break
        if not bool(net.converged):
            break
        q_cond = float(net.res_gen.loc[fict_idx, "q_mvar"])
        points.append((float(v_set), q_cond))
        down_steps += 1
        if prev_q is not None and down_steps >= 3 and q_cond > prev_q + 1e-3:
            break
        prev_q = q_cond

    # Upward sweep above base voltage for full curve context.
    net.res_bus["vm_pu"] = base_vm_vec
    net.res_bus["va_degree"] = base_va_vec
    for v_set in v_up:
        net.gen.at[fict_idx, "vm_pu"] = float(v_set)
        try:
            pp.runpp(
                net,
                algorithm="nr",
                init="results",
                enforce_q_lims=False,
                numba=use_numba(),
                max_iteration=25,
                tolerance_mva=1e-7,
            )
        except Exception:
            break
        if not bool(net.converged):
            break
        q_cond = float(net.res_gen.loc[fict_idx, "q_mvar"])
        points.append((float(v_set), q_cond))

    if not points:
        return QVCurveResult(converged=False, bus_id=bus_id)

    points.sort(key=lambda p: p[0])
    vm_list = [p[0] for p in points]
    q_list = [p[1] for p in points]

    lower_indices = [i for i, v in enumerate(vm_list) if v <= base_v + 1e-6]
    if lower_indices:
        min_idx = min(lower_indices, key=lambda i: q_list[i])
    else:
        min_idx = int(np.argmin(q_list))
    q_margin = max(0.0, -float(q_list[min_idx]))

    return QVCurveResult(
        converged=True,
        bus_id=bus_id,
        vm_pu=vm_list,
        q_demand_mvar=q_list,
        q_margin_mvar=q_margin,
        v_critical_pu=float(vm_list[min_idx]),
    )
