"""Closed-part network synthesis: Ward equivalents, missing transformers, disaggregation, and corridors."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field

from grid_factory.core.adapters import to_pandapower
from grid_factory.core.priors import nearest_voltage_prior
from grid_factory.core.schema import (
    GeneratorSpec,
    GridModel,
    LineSpec,
    LoadSpec,
    ObservationBundle,
    Provenance,
    TransformerSpec,
)
from grid_factory.physics.power_flow import _solve_pp_with_fallback


class WardEquivalentResult(BaseModel):
    internal_buses: list[int] = Field(default_factory=list)
    boundary_buses: list[int] = Field(default_factory=list)
    external_buses: list[int] = Field(default_factory=list)
    equivalent_lines: list[LineSpec] = Field(default_factory=list)
    boundary_shunt_p_mw: dict[int, float] = Field(default_factory=dict)
    boundary_shunt_q_mvar: dict[int, float] = Field(default_factory=dict)
    reduced_grid: GridModel


def compute_ward_equivalent(grid: GridModel, external_buses: set[int]) -> WardEquivalentResult:
    """Compute an exact-at-base-point Ward equivalent eliminating `external_buses`.

    Uses Schur complement on `Ybus` for inter-boundary equivalent branches (`EQUIVALENT`)
    and converts remaining boundary current injections and shunt mismatch into equivalent
    boundary `LoadSpec` elements so AC PF on `reduced_grid` reproduces the internal state.
    """
    bus_map = grid.bus_map()
    ext_set = {b for b in external_buses if b in bus_map}
    if not ext_set:
        return WardEquivalentResult(
            internal_buses=sorted(bus_map.keys()),
            boundary_buses=[],
            external_buses=[],
            reduced_grid=grid.clone(),
        )

    keep_set = set(bus_map.keys()) - ext_set
    if not keep_set:
        raise ValueError("Cannot eliminate all buses in Ward reduction")

    net = to_pandapower(grid)
    ok, _method, err = _solve_pp_with_fallback(net, enforce_q_lims=False)
    if not ok or not hasattr(net, "_ppc") or "internal" not in net._ppc:
        raise RuntimeError(f"Base AC power flow failed before Ward reduction: {err}")

    internal = net._ppc["internal"]
    ybus = internal["Ybus"].toarray().astype(complex)
    v_all = internal["V"].astype(complex)
    i_all = ybus @ v_all
    lookup = net._pd2ppc_lookups["bus"]

    # Determine boundary buses: kept buses directly connected to any external bus.
    mg = grid.to_networkx(include_out_of_service=False, multigraph=False)
    boundary_set: set[int] = set()
    for b in keep_set:
        if b in mg:
            for nb in mg.neighbors(b):
                if nb in ext_set:
                    boundary_set.add(b)
                    break
    internal_set = keep_set - boundary_set

    b_list = sorted(boundary_set)
    e_list = sorted(ext_set)
    i_list = sorted(internal_set)

    b_ppc = np.array([int(lookup[b]) for b in b_list], dtype=int)
    e_ppc = np.array([int(lookup[e]) for e in e_list], dtype=int)

    # Schur complement on Ybus: delta_Y_BB = -Y_BE @ inv(Y_EE) @ Y_EB, delta_I_B = -Y_BE @ inv(Y_EE) @ I_E.
    y_be = ybus[np.ix_(b_ppc, e_ppc)]
    y_eb = ybus[np.ix_(e_ppc, b_ppc)]
    y_ee = ybus[np.ix_(e_ppc, e_ppc)]
    v_b = v_all[b_ppc]
    i_e = i_all[e_ppc]

    try:
        z_eb = np.linalg.solve(y_ee, y_eb)
        z_ie = np.linalg.solve(y_ee, i_e)
    except np.linalg.LinAlgError:
        y_ee_pinv = np.linalg.pinv(y_ee)
        z_eb = y_ee_pinv @ y_eb
        z_ie = y_ee_pinv @ i_e

    delta_y_bb = -(y_be @ z_eb)
    delta_i_b = -(y_be @ z_ie)

    sn_mva = grid.sn_mva
    n_b = len(b_list)
    y_added = np.zeros((n_b, n_b), dtype=complex)
    eq_lines: list[LineSpec] = []
    next_line_id = max((ln.line_id for ln in grid.lines), default=-1) + 1

    for idx_i in range(n_b):
        bi = b_list[idx_i]
        vn_i = bus_map[bi].vn_kv
        for idx_j in range(idx_i + 1, n_b):
            bj = b_list[idx_j]
            vn_j = bus_map[bj].vn_kv
            # Synthesize physical equivalent line only for same-voltage boundary pairs.
            if abs(vn_i - vn_j) / max(vn_i, vn_j) > 0.05:
                continue
            y_ij = -0.5 * (delta_y_bb[idx_i, idx_j] + delta_y_bb[idx_j, idx_i])
            if abs(y_ij) <= 1e-4:
                continue
            z_pu = 1.0 / y_ij
            z_base = (vn_i * vn_i) / sn_mva
            r_ohm = float(np.real(z_pu) * z_base)
            x_ohm = float(np.imag(z_pu) * z_base)
            if abs(x_ohm) < 1e-4 or x_ohm < 0.0:
                continue
            r_ohm_pos = max(r_ohm, 0.0)
            z_actual_pu = complex(r_ohm_pos, x_ohm) / max(z_base, 1e-9)
            y_actual_pu = 1.0 / z_actual_pu
            y_added[idx_i, idx_i] += y_actual_pu
            y_added[idx_j, idx_j] += y_actual_pu
            y_added[idx_i, idx_j] -= y_actual_pu
            y_added[idx_j, idx_i] -= y_actual_pu

            prior = nearest_voltage_prior(vn_i)
            eq_lines.append(
                LineSpec(
                    line_id=next_line_id,
                    name=f"WardEq_{bi}_{bj}",
                    from_bus=bi,
                    to_bus=bj,
                    length_km=1.0,
                    r_ohm_per_km=r_ohm_pos,
                    x_ohm_per_km=x_ohm,
                    c_nf_per_km=0.0,
                    max_i_ka=max(prior.max_i_ka * 2.0, 2.0),
                    in_service=True,
                    provenance=Provenance.EQUIVALENT,
                    r_uncertainty_rel=0.10,
                    x_uncertainty_rel=0.10,
                )
            )
            next_line_id += 1

    # Exact base-point cut-branch complex power leaving B into E (from converged PF results).
    s_cut_mva: dict[int, complex] = {bid: 0j for bid in b_list}
    if len(net.res_line) > 0:
        for ln in grid.lines:
            if not ln.in_service or ln.line_id not in net.res_line.index:
                continue
            if ln.from_bus in boundary_set and ln.to_bus in ext_set:
                p_f = float(net.res_line.loc[ln.line_id, "p_from_mw"])
                q_f = float(net.res_line.loc[ln.line_id, "q_from_mvar"])
                s_cut_mva[ln.from_bus] += complex(p_f, q_f)
            elif ln.to_bus in boundary_set and ln.from_bus in ext_set:
                p_t = float(net.res_line.loc[ln.line_id, "p_to_mw"])
                q_t = float(net.res_line.loc[ln.line_id, "q_to_mvar"])
                s_cut_mva[ln.to_bus] += complex(p_t, q_t)
    if len(net.res_trafo) > 0:
        for tr in grid.transformers:
            if not tr.in_service or tr.trafo_id not in net.res_trafo.index:
                continue
            if tr.hv_bus in boundary_set and tr.lv_bus in ext_set:
                p_h = float(net.res_trafo.loc[tr.trafo_id, "p_hv_mw"])
                q_h = float(net.res_trafo.loc[tr.trafo_id, "q_hv_mvar"])
                s_cut_mva[tr.hv_bus] += complex(p_h, q_h)
            elif tr.lv_bus in boundary_set and tr.hv_bus in ext_set:
                p_l = float(net.res_trafo.loc[tr.trafo_id, "p_lv_mw"])
                q_l = float(net.res_trafo.loc[tr.trafo_id, "q_lv_mvar"])
                s_cut_mva[tr.lv_bus] += complex(p_l, q_l)

    # Subtract complex power leaving B through the newly synthesized eq_lines at base voltages.
    s_eq_lines_mva = v_b * np.conj(y_added @ v_b) * sn_mva

    # Build reduced GridModel containing only I U B buses and their internal elements.
    kept_buses = [b.model_copy(deep=True) for b in grid.buses if b.bus_id in keep_set]
    kept_lines = [
        ln.model_copy(deep=True)
        for ln in grid.lines
        if ln.from_bus in keep_set and ln.to_bus in keep_set
    ] + [ln.model_copy(deep=True) for ln in eq_lines]
    kept_trafos = [
        tr.model_copy(deep=True)
        for tr in grid.transformers
        if tr.hv_bus in keep_set and tr.lv_bus in keep_set
    ]
    kept_gens = [g.model_copy(deep=True) for g in grid.generators if g.bus in keep_set]
    kept_sgens = [sg.model_copy(deep=True) for sg in grid.static_gens if sg.bus in keep_set]
    kept_loads = [ld.model_copy(deep=True) for ld in grid.loads if ld.bus in keep_set]
    kept_shunts = [sh.model_copy(deep=True) for sh in grid.shunts if sh.bus in keep_set]

    next_load_id = max((ld.load_id for ld in grid.loads), default=-1) + 1
    b_shunt_p: dict[int, float] = {}
    b_shunt_q: dict[int, float] = {}
    for idx_i, bid in enumerate(b_list):
        s_ward_load = s_cut_mva[bid] - s_eq_lines_mva[idx_i]
        p_eq = float(np.real(s_ward_load))
        q_eq = float(np.imag(s_ward_load))
        b_shunt_p[bid] = p_eq
        b_shunt_q[bid] = q_eq
        if abs(p_eq) > 1e-6 or abs(q_eq) > 1e-6:
            kept_loads.append(
                LoadSpec(
                    load_id=next_load_id,
                    name=f"WardEqLoad_{bid}",
                    bus=bid,
                    p_mw=p_eq,
                    q_mvar=q_eq,
                    in_service=True,
                    provenance=Provenance.EQUIVALENT,
                )
            )
            next_load_id += 1

    # Ensure reduced grid still has an active slack bus (if the original slack was eliminated).
    has_online_slack = any(g.is_slack and g.in_service for g in kept_gens)
    if not has_online_slack:
        target_slack_bus = b_list[0] if b_list else kept_buses[0].bus_id
        # Prefer a kept online generator on boundary or internal bus.
        promoted = False
        for g in kept_gens:
            if g.in_service:
                ppc_b = int(lookup[g.bus])
                g.is_slack = True
                g.vm_pu = float(abs(v_all[ppc_b]))
                g.va_degree = float(np.degrees(np.angle(v_all[ppc_b])))
                target_slack_bus = g.bus
                promoted = True
                break
        if not promoted:
            ppc_b = int(lookup[target_slack_bus])
            next_gen_id = max((g.gen_id for g in kept_gens), default=-1) + 1
            kept_gens.append(
                GeneratorSpec(
                    gen_id=next_gen_id,
                    name=f"WardSlack_{target_slack_bus}",
                    bus=target_slack_bus,
                    is_slack=True,
                    p_mw=0.0,
                    vm_pu=float(abs(v_all[ppc_b])),
                    va_degree=float(np.degrees(np.angle(v_all[ppc_b]))),
                    p_min_mw=-1e4,
                    p_max_mw=1e4,
                    q_min_mvar=-1e4,
                    q_max_mvar=1e4,
                    sn_mva=max(grid.sn_mva * 5.0, 500.0),
                    provenance=Provenance.EQUIVALENT,
                )
            )
        for b in kept_buses:
            if b.bus_id == target_slack_bus:
                b.bus_type = "slack"

    reduced = GridModel(
        name=f"{grid.name}_ward",
        f_hz=grid.f_hz,
        sn_mva=grid.sn_mva,
        buses=kept_buses,
        lines=kept_lines,
        transformers=kept_trafos,
        generators=kept_gens,
        static_gens=kept_sgens,
        loads=kept_loads,
        shunts=kept_shunts,
        metadata={**grid.metadata, "ward_reduced": True, "external_buses": e_list},
    )

    return WardEquivalentResult(
        internal_buses=i_list,
        boundary_buses=b_list,
        external_buses=e_list,
        equivalent_lines=eq_lines,
        boundary_shunt_p_mw=b_shunt_p,
        boundary_shunt_q_mvar=b_shunt_q,
        reduced_grid=reduced,
    )


def infer_missing_transformers(
    grid: GridModel,
    max_distance: float = 0.35,
) -> tuple[GridModel, list[TransformerSpec]]:
    """Reconnect disconnected grid components using synthetic transformers or tie lines."""
    work = grid.clone()
    bus_map = work.bus_map()
    added_trafos: list[TransformerSpec] = []
    next_tr_id = max((tr.trafo_id for tr in work.transformers), default=-1) + 1
    next_ln_id = max((ln.line_id for ln in work.lines), default=-1) + 1

    def _pair_distance(b1_id: int, b2_id: int) -> tuple[float, float]:
        b1, b2 = bus_map[b1_id], bus_map[b2_id]
        if (
            b1.x_coord is not None
            and b1.y_coord is not None
            and b2.x_coord is not None
            and b2.y_coord is not None
        ):
            dist = math.hypot(b1.x_coord - b2.x_coord, b1.y_coord - b2.y_coord)
        else:
            dist = 0.0
        v_gap = abs(math.log(max(b1.vn_kv, 0.1) / max(b2.vn_kv, 0.1)))
        # Penalize pairs beyond max_distance while still guaranteeing full reconnection.
        penalty = 0.0 if dist <= max_distance else (dist - max_distance) * 2.0
        return (dist + penalty + 0.05 * v_gap, v_gap)

    while True:
        mg = work.to_networkx(include_out_of_service=False, multigraph=False)
        comps = list(nx.connected_components(mg))
        if len(comps) <= 1:
            break
        comp_a = sorted(comps[0])
        other_nodes = sorted(n for c in comps[1:] for n in c)

        best_pair: tuple[int, int] = (comp_a[0], other_nodes[0])
        best_score = float("inf")
        for u in comp_a:
            for v in other_nodes:
                sc, _ = _pair_distance(u, v)
                if sc < best_score:
                    best_score = sc
                    best_pair = (u, v)

        u, v = best_pair
        bu, bv = bus_map[u], bus_map[v]
        if abs(bu.vn_kv - bv.vn_kv) / max(bu.vn_kv, bv.vn_kv) > 0.10:
            hv_bus, lv_bus = (u, v) if bu.vn_kv >= bv.vn_kv else (v, u)
            vn_hv = max(bu.vn_kv, bv.vn_kv)
            vn_lv = min(bu.vn_kv, bv.vn_kv)
            prior = nearest_voltage_prior(vn_hv)
            # Estimate conservative transformer rating from smaller component load/gen.
            sn_est = max(grid.sn_mva * 1.5, 100.0)
            tr = TransformerSpec(
                trafo_id=next_tr_id,
                name=f"SynthTrafo_{hv_bus}_{lv_bus}",
                hv_bus=hv_bus,
                lv_bus=lv_bus,
                sn_mva=sn_est,
                vn_hv_kv=vn_hv,
                vn_lv_kv=vn_lv,
                vk_percent=prior.vk_percent,
                vkr_percent=prior.vkr_percent,
                pfe_kw=prior.pfe_kw_per_mva * sn_est,
                i0_percent=prior.i0_percent,
                in_service=True,
                provenance=Provenance.SYNTHETIC,
            )
            work.transformers.append(tr)
            added_trafos.append(tr)
            next_tr_id += 1
        else:
            prior = nearest_voltage_prior(bu.vn_kv)
            ln = LineSpec(
                line_id=next_ln_id,
                name=f"SynthTie_{u}_{v}",
                from_bus=u,
                to_bus=v,
                length_km=15.0,
                r_ohm_per_km=prior.r_ohm_per_km,
                x_ohm_per_km=prior.x_ohm_per_km,
                c_nf_per_km=prior.c_nf_per_km,
                max_i_ka=prior.max_i_ka,
                in_service=True,
                provenance=Provenance.SYNTHETIC,
                r_uncertainty_rel=0.35,
                x_uncertainty_rel=0.35,
            )
            work.lines.append(ln)
            next_ln_id += 1

    return work, added_trafos


def _compute_capacity_load_weights(grid: GridModel) -> dict[int, float]:
    """Heuristic nodal load prior proportional to incident branch MVA capacity."""
    bus_map = grid.bus_map()
    cap: dict[int, float] = {b.bus_id: 0.0 for b in grid.buses}
    for ln in grid.lines:
        if not ln.in_service:
            continue
        vn = bus_map[ln.from_bus].vn_kv
        s_mva = math.sqrt(3.0) * vn * ln.max_i_ka * ln.df * ln.parallel
        cap[ln.from_bus] = cap.get(ln.from_bus, 0.0) + s_mva
        cap[ln.to_bus] = cap.get(ln.to_bus, 0.0) + s_mva
    for tr in grid.transformers:
        if not tr.in_service:
            continue
        s_mva = tr.sn_mva * tr.df * tr.parallel
        cap[tr.hv_bus] = cap.get(tr.hv_bus, 0.0) + s_mva
        cap[tr.lv_bus] = cap.get(tr.lv_bus, 0.0) + s_mva

    weights: dict[int, float] = {}
    for b in grid.buses:
        base = max(cap.get(b.bus_id, 1.0), 1.0)
        # Favor PQ buses over PV/slack buses when disaggregating zonal loads.
        factor = 1.0 if b.bus_type == "pq" else 0.15
        weights[b.bus_id] = base * factor
    return weights


def disaggregate_zonal_loads(
    grid: GridModel,
    zone_load_p_mw: dict[str, float],
    zone_load_q_mvar: dict[str, float],
    bus_weights: dict[int, float] | None = None,
) -> GridModel:
    """Distribute zonal active/reactive loads onto buses using supplied or capacity weights."""
    work = grid.clone()
    bus_map = work.bus_map()
    prior_w = _compute_capacity_load_weights(work)
    zones = work.zones()

    # Preserve existing load targets per zone when loads exist; otherwise assign to PQ/all buses.
    zone_load_buses: dict[str, list[int]] = {z: [] for z in zones}
    for ld in work.loads:
        if ld.in_service and ld.bus in bus_map:
            z = bus_map[ld.bus].zone
            if ld.bus not in zone_load_buses[z]:
                zone_load_buses[z].append(ld.bus)
    for z in zones:
        if not zone_load_buses[z]:
            pq = [b.bus_id for b in work.buses if b.zone == z and b.bus_type == "pq"]
            zone_load_buses[z] = pq if pq else [b.bus_id for b in work.buses if b.zone == z]

    new_loads: list[LoadSpec] = []
    lid = 0
    for z in zones:
        target_p = float(zone_load_p_mw.get(z, 0.0))
        target_q = float(zone_load_q_mvar.get(z, 0.0))
        if abs(target_p) < 1e-6 and abs(target_q) < 1e-6:
            continue

        has_explicit = bus_weights is not None and any(
            b in bus_map and bus_map[b].zone == z for b in bus_weights
        )
        buses_set = set(zone_load_buses[z])
        if has_explicit and bus_weights is not None:
            for b, w in bus_weights.items():
                if b in bus_map and bus_map[b].zone == z and w > 0.0:
                    buses_set.add(b)
        buses_z = sorted(buses_set)
        if not buses_z:
            continue

        if has_explicit and bus_weights is not None:
            # Never mix explicit normalized shares with capacity priors inside the same zone.
            w_vals = np.array([max(float(bus_weights.get(b, 0.0)), 0.0) for b in buses_z], dtype=float)
        else:
            w_vals = np.array([max(prior_w.get(b, 0.0), 0.0) for b in buses_z], dtype=float)

        if float(w_vals.sum()) <= 1e-9:
            w_vals = np.ones(len(buses_z), dtype=float)
        shares = w_vals / float(w_vals.sum())
        for b, s in zip(buses_z, shares):
            if s <= 1e-9:
                continue
            new_loads.append(
                LoadSpec(
                    load_id=lid,
                    name=f"DisaggLoad_{z}_{b}",
                    bus=b,
                    p_mw=float(target_p * s),
                    q_mvar=float(target_q * s),
                    in_service=True,
                    provenance=Provenance.OBSERVED if has_explicit else Provenance.INFERRED,
                )
            )
            lid += 1

    work.loads = new_loads
    return work


def synthesize_hidden_corridors(
    grid: GridModel,
    observations: ObservationBundle,
    max_candidates: int = 3,
) -> tuple[GridModel, list[LineSpec]]:
    """Propose conservative synthetic shortcut lines in uncertain high-loss zones."""
    work = grid.clone()
    bus_map = work.bus_map()
    g = work.to_networkx(include_out_of_service=False, multigraph=False)

    # Rank zones by mean observed loss-to-load ratio and count of inferred lines.
    zone_loss_ratio: dict[str, float] = {z: 0.0 for z in work.zones()}
    if observations.snapshots:
        for z in work.zones():
            ratios = [
                s.zone_reported_loss_mw.get(z, 0.0) / max(abs(s.zone_load_p_mw.get(z, 0.0)), 10.0)
                for s in observations.snapshots
            ]
            zone_loss_ratio[z] = float(np.mean(ratios))
    zone_inferred_cnt: dict[str, int] = {z: 0 for z in work.zones()}
    for ln in work.lines:
        if ln.provenance == Provenance.INFERRED:
            zone_inferred_cnt[bus_map[ln.from_bus].zone] += 1
            zone_inferred_cnt[bus_map[ln.to_bus].zone] += 1

    candidates: list[tuple[float, int, int]] = []
    nodes = sorted(g.nodes())
    all_sp = dict(nx.all_pairs_shortest_path_length(g, cutoff=3))
    for i, u in enumerate(nodes):
        bu = bus_map[u]
        for v in nodes[i + 1 :]:
            bv = bus_map[v]
            if abs(bu.vn_kv - bv.vn_kv) / max(bu.vn_kv, bv.vn_kv) > 0.05:
                continue
            hops = all_sp.get(u, {}).get(v)
            if hops is None or hops < 2 or hops > 3:
                continue
            if bu.x_coord is not None and bu.y_coord is not None and bv.x_coord is not None and bv.y_coord is not None:
                dist = math.hypot(bu.x_coord - bv.x_coord, bu.y_coord - bv.y_coord)
            else:
                dist = 1.0
            z_bonus = (
                zone_loss_ratio.get(bu.zone, 0.0)
                + zone_loss_ratio.get(bv.zone, 0.0)
                + 0.01 * (zone_inferred_cnt.get(bu.zone, 0) + zone_inferred_cnt.get(bv.zone, 0))
            )
            score = (hops * 0.1 + z_bonus) / max(dist, 0.05)
            candidates.append((score, u, v))

    candidates.sort(key=lambda item: item[0], reverse=True)
    added: list[LineSpec] = []
    next_id = max((ln.line_id for ln in work.lines), default=-1) + 1
    for _score, u, v in candidates[:max_candidates]:
        vn = bus_map[u].vn_kv
        prior = nearest_voltage_prior(vn)
        if vn < 10.0:
            same_cls = [
                el
                for el in work.lines
                if el.in_service
                and abs(bus_map[el.from_bus].vn_kv - vn) / max(vn, 1e-6) <= 0.05
                and el.x_ohm_per_km != 0.0
            ]
            if same_cls:
                r_base = float(np.median([el.r_ohm_per_km for el in same_cls]))
                x_base = float(np.median([abs(el.x_ohm_per_km) for el in same_cls]))
                c_base = float(np.median([el.c_nf_per_km for el in same_cls]))
                i_base = float(np.median([el.max_i_ka for el in same_cls]))
                length_km = float(np.median([el.length_km for el in same_cls]))
            else:
                r_base, x_base, c_base, i_base, length_km = (
                    prior.r_ohm_per_km,
                    prior.x_ohm_per_km,
                    prior.c_nf_per_km,
                    prior.max_i_ka,
                    40.0,
                )
        else:
            r_base, x_base, c_base, i_base, length_km = (
                prior.r_ohm_per_km,
                prior.x_ohm_per_km,
                prior.c_nf_per_km,
                prior.max_i_ka,
                40.0,
            )
        # Start conservative (high impedance) so calibration can tighten or effectively disable it.
        ln = LineSpec(
            line_id=next_id,
            name=f"CandCorridor_{u}_{v}",
            from_bus=u,
            to_bus=v,
            length_km=max(length_km, 0.1),
            r_ohm_per_km=max(r_base * 2.5, 0.0),
            x_ohm_per_km=max(x_base * 2.5, 1e-4),
            c_nf_per_km=max(c_base * 0.5, 0.0),
            max_i_ka=max(i_base, 1e-3),
            in_service=True,
            provenance=Provenance.SYNTHETIC,
            r_uncertainty_rel=0.60,
            x_uncertainty_rel=0.60,
        )
        work.lines.append(ln)
        added.append(ln)
        next_id += 1

    return work, added
