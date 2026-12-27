"""Pure PyTorch graph encoder and exact differentiable AC power-flow physics layer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch

from grid_factory.core.schema import GridModel, ObservationBundle, Provenance, SnapshotObservation
from grid_factory.physics.power_flow import apply_dlr_to_grid, run_ac_power_flow
from grid_factory.physics.security import _find_true_bridges_multigraph


@dataclass
class BranchPhysics:
    """Differentiable pi-model branch parameters for all in-service lines and transformers."""

    from_idx: torch.Tensor
    to_idx: torch.Tensor
    branch_types: list[Literal["line", "trafo"]]
    branch_ids: list[int]
    g_series_pu: torch.Tensor
    b_series_pu: torch.Tensor
    g_shunt_from_pu: torch.Tensor
    b_shunt_from_pu: torch.Tensor
    g_shunt_to_pu: torch.Tensor
    b_shunt_to_pu: torch.Tensor
    tap_ratio: torch.Tensor
    shift_rad: torch.Tensor
    max_s_pu: torch.Tensor
    line_mask: torch.Tensor
    line_ids: list[int]
    line_vn_from_kv: torch.Tensor
    line_max_i_ka: torch.Tensor
    line_df_parallel: torch.Tensor


@dataclass
class GridGraphData:
    """Encoded power-grid graph ready for CPU PyTorch GNN surrogates and physics losses."""

    node_features: torch.Tensor
    edge_index: torch.Tensor
    edge_features: torch.Tensor
    bus_ids: list[int]
    bus_id_to_idx: dict[int, int]
    slack_mask: torch.Tensor
    pv_mask: torch.Tensor
    pq_mask: torch.Tensor
    vm_set_pu: torch.Tensor
    va_set_rad: torch.Tensor
    p_inj_pu: torch.Tensor
    q_inj_pu: torch.Tensor
    shunt_g_pu: torch.Tensor
    shunt_b_pu: torch.Tensor
    sn_mva: float
    branch_physics: BranchPhysics
    line_edge_positions: dict[int, tuple[int, int]]


@dataclass
class SurrogateSample:
    """Supervised operating-point sample pairing an encoded graph with AC PF targets."""

    graph: GridGraphData
    target_vm_pu: torch.Tensor
    target_va_rad: torch.Tensor
    target_line_p_from_mw: torch.Tensor
    target_line_q_from_mvar: torch.Tensor
    target_total_loss_mw: float
    grid: GridModel


def _compute_transformer_tap(
    vn_hv_kv: float,
    vn_lv_kv: float,
    bus_hv_vn_kv: float,
    bus_lv_vn_kv: float,
    tap_pos: float | None,
    tap_neutral: float | None,
    tap_step_percent: float | None,
    tap_side: str | None,
) -> float:
    nom_ratio = (vn_hv_kv / max(bus_hv_vn_kv, 1e-6)) / max(vn_lv_kv / max(bus_lv_vn_kv, 1e-6), 1e-6)
    if tap_pos is None or tap_neutral is None or tap_step_percent is None:
        return float(max(nom_ratio, 1e-4))
    step = 1.0 + (tap_pos - tap_neutral) * tap_step_percent / 100.0
    if step <= 1e-4:
        step = 1.0
    if tap_side == "lv":
        return float(max(nom_ratio / step, 1e-4))
    return float(max(nom_ratio * step, 1e-4))


def encode_grid_to_graph(
    grid: GridModel,
    observation: SnapshotObservation | None = None,
    dtype: torch.dtype = torch.float32,
) -> GridGraphData:
    """Convert a Canonical Grid IR `GridModel` into a PyTorch graph with exact p.u. physics."""
    sn_mva = float(grid.sn_mva)
    f_hz = float(grid.f_hz)
    buses = sorted(grid.buses, key=lambda b: b.bus_id)
    n_bus = len(buses)
    bus_ids = [b.bus_id for b in buses]
    bus_id_to_idx = {bid: i for i, bid in enumerate(bus_ids)}
    bus_map = {b.bus_id: b for b in buses}

    slack_mask = np.zeros(n_bus, dtype=bool)
    pv_mask = np.zeros(n_bus, dtype=bool)
    pq_mask = np.ones(n_bus, dtype=bool)
    vm_set = np.ones(n_bus, dtype=float)
    va_set_rad = np.zeros(n_bus, dtype=float)
    p_gen = np.zeros(n_bus, dtype=float)
    p_load = np.zeros(n_bus, dtype=float)
    q_load = np.zeros(n_bus, dtype=float)
    q_sgen = np.zeros(n_bus, dtype=float)
    shunt_g = np.zeros(n_bus, dtype=float)
    shunt_b = np.zeros(n_bus, dtype=float)
    gen_q_min = np.zeros(n_bus, dtype=float)
    gen_q_max = np.zeros(n_bus, dtype=float)
    vn_arr = np.array([b.vn_kv for b in buses], dtype=float)

    for g in grid.generators:
        if not g.in_service or g.bus not in bus_id_to_idx:
            continue
        i = bus_id_to_idx[g.bus]
        p_gen[i] += g.p_mw / sn_mva
        gen_q_min[i] += g.q_min_mvar / sn_mva
        gen_q_max[i] += g.q_max_mvar / sn_mva
        if g.is_slack:
            slack_mask[i] = True
            pv_mask[i] = False
            pq_mask[i] = False
            vm_set[i] = g.vm_pu
            va_set_rad[i] = math.radians(g.va_degree)
        elif not slack_mask[i]:
            pv_mask[i] = True
            pq_mask[i] = False
            vm_set[i] = g.vm_pu

    for sg in grid.static_gens:
        if not sg.in_service or sg.bus not in bus_id_to_idx:
            continue
        i = bus_id_to_idx[sg.bus]
        p_gen[i] += sg.p_mw / sn_mva
        q_sgen[i] += sg.q_mvar / sn_mva

    for ld in grid.loads:
        if not ld.in_service or ld.bus not in bus_id_to_idx:
            continue
        i = bus_id_to_idx[ld.bus]
        p_load[i] += ld.p_mw / sn_mva
        q_load[i] += ld.q_mvar / sn_mva

    for sh in grid.shunts:
        if not sh.in_service or sh.bus not in bus_id_to_idx:
            continue
        i = bus_id_to_idx[sh.bus]
        v_scale = 1.0
        if sh.vn_kv is not None and sh.vn_kv > 0.0:
            v_scale = (bus_map[sh.bus].vn_kv / sh.vn_kv) ** 2
        # In pandapower, q_mvar < 0 is capacitive (injects reactive power -> positive B_shunt).
        shunt_g[i] += (sh.p_mw * sh.step * v_scale) / sn_mva
        shunt_b[i] += (-sh.q_mvar * sh.step * v_scale) / sn_mva

    # Fallback: ensure at least one slack bus if none flagged in generators.
    if not np.any(slack_mask) and n_bus > 0:
        for i, b in enumerate(buses):
            if b.bus_type == "slack":
                slack_mask[i] = True
                pv_mask[i] = False
                pq_mask[i] = False
                break
        if not np.any(slack_mask):
            slack_mask[0] = True
            pv_mask[0] = False
            pq_mask[0] = False

    # Net specified power injection (outflow = p_calc - p_inj = 0).
    p_inj = p_gen - p_load
    q_inj = q_sgen - q_load

    # Build node degrees and observed mask features.
    deg = np.zeros(n_bus, dtype=float)
    obs_vm_mask = np.zeros(n_bus, dtype=float)
    obs_vm_val = np.zeros(n_bus, dtype=float)
    if observation is not None:
        for bid, vm in observation.observed_bus_vm_pu.items():
            if bid in bus_id_to_idx:
                i = bus_id_to_idx[bid]
                obs_vm_mask[i] = 1.0
                obs_vm_val[i] = vm - 1.0

    # Branch physics & directed edges.
    u_list: list[int] = []
    v_list: list[int] = []
    b_types: list[Literal["line", "trafo"]] = []
    b_ids: list[int] = []
    g_s_list: list[float] = []
    b_s_list: list[float] = []
    g_shf_list: list[float] = []
    b_shf_list: list[float] = []
    g_sht_list: list[float] = []
    b_sht_list: list[float] = []
    tap_list: list[float] = []
    shift_list: list[float] = []
    max_s_list: list[float] = []
    line_mask_list: list[bool] = []
    line_ids: list[int] = []
    line_vn_from_list: list[float] = []
    line_max_i_list: list[float] = []
    line_df_par_list: list[float] = []

    edge_src: list[int] = []
    edge_dst: list[int] = []
    edge_feats: list[list[float]] = []
    line_edge_positions: dict[int, tuple[int, int]] = {}

    obs_p_map = observation.observed_line_p_from_mw if observation is not None else {}

    for ln in grid.lines:
        if not ln.in_service or ln.from_bus not in bus_id_to_idx or ln.to_bus not in bus_id_to_idx:
            continue
        u = bus_id_to_idx[ln.from_bus]
        v = bus_id_to_idx[ln.to_bus]
        deg[u] += 1.0
        deg[v] += 1.0

        vn_kv = bus_map[ln.from_bus].vn_kv
        z_base = max((vn_kv * vn_kv) / sn_mva, 1e-12)
        par = float(max(ln.parallel, 1))
        r_pu = (ln.r_ohm_per_km * ln.length_km / par) / z_base
        x_pu = (ln.x_ohm_per_km * ln.length_km / par) / z_base
        denom = max(r_pu * r_pu + x_pu * x_pu, 1e-12)
        g_s = r_pu / denom
        b_s = -x_pu / denom
        b_sh_tot = 2.0 * math.pi * f_hz * (ln.c_nf_per_km * 1e-9) * ln.length_km * par * z_base
        g_sh_tot = (ln.g_us_per_km * 1e-6) * ln.length_km * par * z_base
        max_s_pu = (math.sqrt(3.0) * vn_kv * ln.max_i_ka * ln.df * par) / sn_mva

        u_list.append(u)
        v_list.append(v)
        b_types.append("line")
        b_ids.append(ln.line_id)
        g_s_list.append(g_s)
        b_s_list.append(b_s)
        g_shf_list.append(0.5 * g_sh_tot)
        b_shf_list.append(0.5 * b_sh_tot)
        g_sht_list.append(0.5 * g_sh_tot)
        b_sht_list.append(0.5 * b_sh_tot)
        tap_list.append(1.0)
        shift_list.append(0.0)
        max_s_list.append(max(max_s_pu, 1e-4))
        line_mask_list.append(True)
        line_ids.append(ln.line_id)
        line_vn_from_list.append(vn_kv)
        line_max_i_list.append(ln.max_i_ka)
        line_df_par_list.append(ln.df * par)

        is_inferred = 1.0 if ln.provenance in (Provenance.INFERRED, Provenance.SYNTHETIC, Provenance.EQUIVALENT) else 0.0
        obs_mask = 1.0 if ln.line_id in obs_p_map else 0.0
        obs_val = float(obs_p_map[ln.line_id]) / sn_mva if ln.line_id in obs_p_map else 0.0
        unc = 0.5 * (ln.r_uncertainty_rel + ln.x_uncertainty_rel)
        base_feat = [
            math.tanh(g_s / 20.0),
            math.tanh(b_s / 50.0),
            math.tanh(b_sh_tot),
            1.0,  # tap
            0.0,  # shift
            0.0,  # is_trafo
            math.log1p(max(max_s_pu, 0.0)) / 4.0,
            is_inferred,
            obs_mask,
            math.tanh(unc),
        ]
        fwd_pos = len(edge_src)
        edge_src.extend([u, v])
        edge_dst.extend([v, u])
        edge_feats.append(base_feat)
        rev_feat = list(base_feat)
        if obs_mask > 0.0:
            rev_feat[8] = 1.0 + 0.0 * obs_val
        edge_feats.append(rev_feat)
        line_edge_positions[ln.line_id] = (fwd_pos, fwd_pos + 1)

    for tr in grid.transformers:
        if not tr.in_service or tr.hv_bus not in bus_id_to_idx or tr.lv_bus not in bus_id_to_idx:
            continue
        u = bus_id_to_idx[tr.hv_bus]
        v = bus_id_to_idx[tr.lv_bus]
        deg[u] += 1.0
        deg[v] += 1.0

        par = float(max(tr.parallel, 1))
        z_pu = (tr.vk_percent / 100.0) * (sn_mva / max(tr.sn_mva, 1e-6)) / par
        r_pu = (tr.vkr_percent / 100.0) * (sn_mva / max(tr.sn_mva, 1e-6)) / par
        x_pu = math.sqrt(max(z_pu * z_pu - r_pu * r_pu, 1e-12))
        denom = max(r_pu * r_pu + x_pu * x_pu, 1e-12)
        g_s = r_pu / denom
        b_s = -x_pu / denom

        # Magnetizing shunt admittance (core losses & no-load current).
        g_m = ((tr.pfe_kw / 1000.0) / sn_mva) * par
        y_m = (abs(tr.i0_percent) / 100.0) * (tr.sn_mva / sn_mva) * par
        b_m_mag = math.sqrt(max(y_m * y_m - g_m * g_m, 0.0))
        sign_i0 = -1.0 if tr.i0_percent < 0.0 else 1.0
        b_m = -sign_i0 * b_m_mag

        tap = _compute_transformer_tap(
            tr.vn_hv_kv,
            tr.vn_lv_kv,
            bus_map[tr.hv_bus].vn_kv,
            bus_map[tr.lv_bus].vn_kv,
            tr.tap_pos,
            tr.tap_neutral,
            tr.tap_step_percent,
            tr.tap_side,
        )
        shift = math.radians(tr.shift_degree)
        max_s_pu = (tr.sn_mva * (tr.max_loading_percent / 100.0) * tr.df * par) / sn_mva

        u_list.append(u)
        v_list.append(v)
        b_types.append("trafo")
        b_ids.append(tr.trafo_id)
        g_s_list.append(g_s)
        b_s_list.append(b_s)
        # Split magnetizing branch across HV/LV pi ports (pandapower T-to-pi approximation).
        g_shf_list.append(0.5 * g_m * tap * tap)
        b_shf_list.append(0.5 * b_m * tap * tap)
        g_sht_list.append(0.5 * g_m)
        b_sht_list.append(0.5 * b_m)
        tap_list.append(tap)
        shift_list.append(shift)
        max_s_list.append(max(max_s_pu, 1e-4))
        line_mask_list.append(False)

        is_inferred = 1.0 if tr.provenance in (Provenance.INFERRED, Provenance.SYNTHETIC, Provenance.EQUIVALENT) else 0.0
        feat_fwd = [
            math.tanh(g_s / 20.0),
            math.tanh(b_s / 50.0),
            math.tanh(b_m),
            tap,
            shift,
            1.0,  # is_trafo
            math.log1p(max(max_s_pu, 0.0)) / 4.0,
            is_inferred,
            0.0,
            0.0,
        ]
        feat_rev = list(feat_fwd)
        feat_rev[3] = 1.0 / max(tap, 1e-4)
        feat_rev[4] = -shift
        edge_src.extend([u, v])
        edge_dst.extend([v, u])
        edge_feats.extend([feat_fwd, feat_rev])

    # Node features [N, 14].
    node_feats = np.zeros((n_bus, 14), dtype=float)
    for i in range(n_bus):
        node_feats[i, 0] = 1.0 if slack_mask[i] else 0.0
        node_feats[i, 1] = 1.0 if pv_mask[i] else 0.0
        node_feats[i, 2] = 1.0 if pq_mask[i] else 0.0
        node_feats[i, 3] = math.log1p(max(vn_arr[i], 0.0)) / 6.5
        node_feats[i, 4] = math.asinh(p_gen[i])
        node_feats[i, 5] = math.asinh(p_load[i])
        node_feats[i, 6] = math.asinh(q_load[i] - q_sgen[i])
        node_feats[i, 7] = vm_set[i] - 1.0
        node_feats[i, 8] = math.tanh(shunt_g[i])
        node_feats[i, 9] = math.tanh(shunt_b[i])
        node_feats[i, 10] = math.log1p(deg[i]) / 3.0
        node_feats[i, 11] = math.tanh(0.5 * (gen_q_max[i] - gen_q_min[i]) / 5.0)
        node_feats[i, 12] = obs_vm_mask[i]
        node_feats[i, 13] = obs_vm_val[i] * 10.0

    branch_physics = BranchPhysics(
        from_idx=torch.tensor(u_list, dtype=torch.long),
        to_idx=torch.tensor(v_list, dtype=torch.long),
        branch_types=b_types,
        branch_ids=b_ids,
        g_series_pu=torch.tensor(g_s_list, dtype=dtype),
        b_series_pu=torch.tensor(b_s_list, dtype=dtype),
        g_shunt_from_pu=torch.tensor(g_shf_list, dtype=dtype),
        b_shunt_from_pu=torch.tensor(b_shf_list, dtype=dtype),
        g_shunt_to_pu=torch.tensor(g_sht_list, dtype=dtype),
        b_shunt_to_pu=torch.tensor(b_sht_list, dtype=dtype),
        tap_ratio=torch.tensor(tap_list, dtype=dtype),
        shift_rad=torch.tensor(shift_list, dtype=dtype),
        max_s_pu=torch.tensor(max_s_list, dtype=dtype),
        line_mask=torch.tensor(line_mask_list, dtype=torch.bool),
        line_ids=line_ids,
        line_vn_from_kv=torch.tensor(line_vn_from_list, dtype=dtype),
        line_max_i_ka=torch.tensor(line_max_i_list, dtype=dtype),
        line_df_parallel=torch.tensor(line_df_par_list, dtype=dtype),
    )

    if edge_src:
        edge_index = torch.tensor([edge_src, edge_dst], dtype=torch.long)
        edge_features = torch.tensor(edge_feats, dtype=dtype)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_features = torch.zeros((0, 10), dtype=dtype)

    return GridGraphData(
        node_features=torch.tensor(node_feats, dtype=dtype),
        edge_index=edge_index,
        edge_features=edge_features,
        bus_ids=bus_ids,
        bus_id_to_idx=bus_id_to_idx,
        slack_mask=torch.tensor(slack_mask, dtype=torch.bool),
        pv_mask=torch.tensor(pv_mask, dtype=torch.bool),
        pq_mask=torch.tensor(pq_mask, dtype=torch.bool),
        vm_set_pu=torch.tensor(vm_set, dtype=dtype),
        va_set_rad=torch.tensor(va_set_rad, dtype=dtype),
        p_inj_pu=torch.tensor(p_inj, dtype=dtype),
        q_inj_pu=torch.tensor(q_inj, dtype=dtype),
        shunt_g_pu=torch.tensor(shunt_g, dtype=dtype),
        shunt_b_pu=torch.tensor(shunt_b, dtype=dtype),
        sn_mva=sn_mva,
        branch_physics=branch_physics,
        line_edge_positions=line_edge_positions,
    )


def compute_ac_physics_torch(
    vm_pu: torch.Tensor,
    va_rad: torch.Tensor,
    graph: GridGraphData,
) -> dict[str, torch.Tensor]:
    """Compute exact differentiable AC branch flows, losses, and nodal Kirchhoff mismatches."""
    bp = graph.branch_physics
    n_bus = vm_pu.shape[0]
    if bp.from_idx.numel() == 0:
        zeros_b = torch.zeros(n_bus, dtype=vm_pu.dtype, device=vm_pu.device)
        zeros_e = torch.zeros(0, dtype=vm_pu.dtype, device=vm_pu.device)
        return {
            "p_from_pu": zeros_e,
            "q_from_pu": zeros_e,
            "p_to_pu": zeros_e,
            "q_to_pu": zeros_e,
            "s_from_pu": zeros_e,
            "s_to_pu": zeros_e,
            "line_p_from_pu": zeros_e,
            "line_q_from_pu": zeros_e,
            "line_s_max_pu": zeros_e,
            "line_loading_pct": zeros_e,
            "branch_loss_p_pu": zeros_e,
            "total_loss_pu": zeros_b.sum(),
            "p_calc_pu": zeros_b,
            "q_calc_pu": zeros_b,
            "dp_pu": -graph.p_inj_pu,
            "dq_pu": -graph.q_inj_pu,
        }

    u = bp.from_idx
    v = bp.to_idx
    vi = vm_pu[u]
    vj = vm_pu[v]
    dtheta = va_rad[u] - va_rad[v] - bp.shift_rad
    cos_dt = torch.cos(dtheta)
    sin_dt = torch.sin(dtheta)
    t = bp.tap_ratio
    g_s = bp.g_series_pu
    b_s = bp.b_series_pu

    p_from_pu = (vi * vi / (t * t)) * (g_s + bp.g_shunt_from_pu) - (vi * vj / t) * (g_s * cos_dt + b_s * sin_dt)
    q_from_pu = -(vi * vi / (t * t)) * (b_s + bp.b_shunt_from_pu) - (vi * vj / t) * (g_s * sin_dt - b_s * cos_dt)
    p_to_pu = (vj * vj) * (g_s + bp.g_shunt_to_pu) - (vi * vj / t) * (g_s * cos_dt - b_s * sin_dt)
    q_to_pu = -(vj * vj) * (b_s + bp.b_shunt_to_pu) + (vi * vj / t) * (g_s * sin_dt + b_s * cos_dt)

    branch_loss_p_pu = p_from_pu + p_to_pu
    total_loss_pu = branch_loss_p_pu.sum()

    # Exact current-based line loading % matching pandapower convention: I_kA = S_MVA / (sqrt(3) * V_kV * vm_pu).
    s_from_pu = torch.sqrt(torch.clamp(p_from_pu * p_from_pu + q_from_pu * q_from_pu, min=1e-12))
    s_to_pu = torch.sqrt(torch.clamp(p_to_pu * p_to_pu + q_to_pu * q_to_pu, min=1e-12))

    line_mask = bp.line_mask
    line_p_from_pu = p_from_pu[line_mask]
    line_q_from_pu = q_from_pu[line_mask]
    line_s_max_pu = torch.maximum(s_from_pu[line_mask], s_to_pu[line_mask])
    if bp.line_ids:
        i_from_ka = (s_from_pu[line_mask] * graph.sn_mva) / torch.clamp(
            math.sqrt(3.0) * bp.line_vn_from_kv * torch.clamp(vi[line_mask], min=0.1), min=1e-6
        )
        i_to_ka = (s_to_pu[line_mask] * graph.sn_mva) / torch.clamp(
            math.sqrt(3.0) * bp.line_vn_from_kv * torch.clamp(vj[line_mask], min=0.1), min=1e-6
        )
        i_max_ka = torch.maximum(i_from_ka, i_to_ka)
        line_loading_pct = (i_max_ka / torch.clamp(bp.line_max_i_ka * bp.line_df_parallel, min=1e-6)) * 100.0
    else:
        line_loading_pct = torch.zeros(0, dtype=vm_pu.dtype, device=vm_pu.device)

    p_calc_pu = torch.zeros(n_bus, dtype=vm_pu.dtype, device=vm_pu.device)
    q_calc_pu = torch.zeros(n_bus, dtype=vm_pu.dtype, device=vm_pu.device)
    p_calc_pu = p_calc_pu.index_add(0, u, p_from_pu).index_add(0, v, p_to_pu)
    q_calc_pu = q_calc_pu.index_add(0, u, q_from_pu).index_add(0, v, q_to_pu)

    # Shunt admittance outflow: P_sh = V^2 * G_sh, Q_sh = -V^2 * B_sh.
    v2 = vm_pu * vm_pu
    p_calc_pu = p_calc_pu + v2 * graph.shunt_g_pu
    q_calc_pu = q_calc_pu - v2 * graph.shunt_b_pu

    dp_pu = p_calc_pu - graph.p_inj_pu
    dq_pu = q_calc_pu - graph.q_inj_pu

    return {
        "p_from_pu": p_from_pu,
        "q_from_pu": q_from_pu,
        "p_to_pu": p_to_pu,
        "q_to_pu": q_to_pu,
        "s_from_pu": s_from_pu,
        "s_to_pu": s_to_pu,
        "line_p_from_pu": line_p_from_pu,
        "line_q_from_pu": line_q_from_pu,
        "line_s_max_pu": line_s_max_pu,
        "line_loading_pct": line_loading_pct,
        "branch_loss_p_pu": branch_loss_p_pu,
        "total_loss_pu": total_loss_pu,
        "p_calc_pu": p_calc_pu,
        "q_calc_pu": q_calc_pu,
        "dp_pu": dp_pu,
        "dq_pu": dq_pu,
    }


def generate_surrogate_dataset(
    base_grid: GridModel,
    n_samples: int = 60,
    include_n1_outages: bool = True,
    weather_variation: bool = True,
    seed: int = 42,
) -> list[SurrogateSample]:
    """Generate diverse converged AC PF operating points for PI-GNN surrogate training."""
    rng = np.random.default_rng(seed)
    zones = base_grid.zones()
    bridge_keys = _find_true_bridges_multigraph(base_grid)
    outage_candidates = [
        ln.line_id
        for ln in base_grid.lines
        if ln.in_service and f"line:{ln.line_id}" not in bridge_keys
    ]

    samples: list[SurrogateSample] = []
    attempts = 0
    max_attempts = max(n_samples * 3, 20)

    while len(samples) < n_samples and attempts < max_attempts:
        attempts += 1
        g = base_grid.clone()
        bus_map = g.bus_map()

        global_scale = float(rng.uniform(0.72, 1.30))
        zone_mult = {z: float(np.clip(rng.normal(1.0, 0.12), 0.70, 1.35)) for z in zones}
        for ld in g.loads:
            if ld.in_service and ld.bus in bus_map:
                z = bus_map[ld.bus].zone
                m = global_scale * zone_mult[z]
                ld.p_mw *= m
                ld.q_mvar *= m

        for gen in g.generators:
            if gen.in_service and not gen.is_slack and gen.bus in bus_map:
                z = bus_map[gen.bus].zone
                m = global_scale * (0.5 + 0.5 * zone_mult[z])
                gen.p_mw = float(np.clip(gen.p_mw * m, gen.p_min_mw, gen.p_max_mw))

        if include_n1_outages and outage_candidates and rng.random() < 0.25:
            out_lid = int(rng.choice(outage_candidates))
            for ln in g.lines:
                if ln.line_id == out_lid:
                    ln.in_service = False
                    break

        if weather_variation:
            t_amb = float(rng.uniform(0.0, 38.0))
            wind = float(rng.uniform(0.8, 8.0))
            g_eff = apply_dlr_to_grid(g, ambient_temp_c=t_amb, wind_speed_ms=wind)
        else:
            g_eff = g

        pf = run_ac_power_flow(g_eff)
        if not pf.converged:
            continue

        graph = encode_grid_to_graph(g_eff)
        t_vm = torch.tensor([pf.bus_vm_pu[bid] for bid in graph.bus_ids], dtype=torch.float32)
        t_va = torch.tensor([math.radians(pf.bus_va_deg[bid]) for bid in graph.bus_ids], dtype=torch.float32)
        t_lp = torch.tensor([pf.line_p_from_mw.get(lid, 0.0) for lid in graph.branch_physics.line_ids], dtype=torch.float32)
        t_lq = torch.tensor([pf.line_q_from_mvar.get(lid, 0.0) for lid in graph.branch_physics.line_ids], dtype=torch.float32)

        samples.append(
            SurrogateSample(
                graph=graph,
                target_vm_pu=t_vm,
                target_va_rad=t_va,
                target_line_p_from_mw=t_lp,
                target_line_q_from_mvar=t_lq,
                target_total_loss_mw=float(pf.total_loss_p_mw),
                grid=g_eff,
            )
        )

    return samples
