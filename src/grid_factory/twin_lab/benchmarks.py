"""Synthetic Twin-Lab IEEE benchmarks and correlated multi-timestep dataset generator."""

from __future__ import annotations

import math
from typing import Any, Literal

import networkx as nx
import numpy as np
import pandapower as pp
import pandapower.networks as pn
from pydantic import BaseModel, Field

from grid_factory.core.adapters import from_pandapower, to_pandapower, use_numba
from grid_factory.core.priors import FUEL_DYNAMIC_PRIORS, nearest_voltage_prior
from grid_factory.core.schema import GridModel
from grid_factory.physics.power_flow import PowerFlowResult, run_ac_power_flow


class GroundTruthSnapshot(BaseModel):
    step_index: int
    timestamp_label: str
    load_scale: float
    ambient_temp_c: float
    wind_speed_ms: float
    solar_irradiance_wm2: float
    outaged_lines: list[int] = Field(default_factory=list)
    grid_state: GridModel
    pf_result: PowerFlowResult
    zone_load_p_mw: dict[str, float] = Field(default_factory=dict)
    zone_load_q_mvar: dict[str, float] = Field(default_factory=dict)
    zone_gen_p_mw: dict[str, float] = Field(default_factory=dict)
    zone_nontechnical_loss_mw: dict[str, float] = Field(default_factory=dict)
    zone_total_loss_mw: dict[str, float] = Field(default_factory=dict)


class TwinGroundTruthDataset(BaseModel):
    case_name: str
    seed: int
    base_grid: GridModel
    snapshots: list[GroundTruthSnapshot] = Field(default_factory=list)
    injected_nontechnical_zones: dict[str, tuple[float, float]] = Field(default_factory=dict)
    stability_cache: dict[str, Any] = Field(default_factory=dict)


def _partition_connected_zones(grid: GridModel, n_zones: int) -> dict[int, str]:
    """Deterministically partition grid buses into n_zones contiguous connected zones."""
    g = grid.to_networkx(include_out_of_service=False, multigraph=False)
    nodes = sorted(g.nodes())
    if n_zones <= 1 or len(nodes) <= n_zones:
        return {b: "Z0" for b in nodes}

    # Farthest-point seeding using shortest-path distances (deterministic starting at first node).
    seeds = [nodes[0]]
    all_dists: dict[int, dict[int, int]] = {}
    while len(seeds) < n_zones:
        last = seeds[-1]
        if last not in all_dists:
            all_dists[last] = dict(nx.single_source_shortest_path_length(g, last))
        best_node = None
        best_min_dist = -1
        for u in nodes:
            if u in seeds:
                continue
            min_d = min(all_dists[s].get(u, 10**6) for s in seeds)
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_node = u
        if best_node is None:
            break
        seeds.append(best_node)

    # Multi-source BFS ensures every zone is connected around its seed.
    owner: dict[int, str] = {}
    frontier: list[tuple[int, int]] = []
    for z_idx, s in enumerate(seeds):
        owner[s] = f"Z{z_idx}"
        frontier.append((s, z_idx))

    head = 0
    while head < len(frontier):
        u, z_idx = frontier[head]
        head += 1
        for v in sorted(g.neighbors(u)):
            if v not in owner:
                owner[v] = f"Z{z_idx}"
                frontier.append((v, z_idx))

    # Assign any disconnected isolated bus to Z0.
    for u in nodes:
        owner.setdefault(u, "Z0")
    return owner


def load_ieee_benchmark(
    case_name: Literal["ieee14", "ieee39", "ieee118"],
    n_zones: int = 3,
    seed: int = 42,
) -> GridModel:
    """Load and normalize an IEEE benchmark case with zones, thermal limits, dynamic params, and layout."""
    loaders = {
        "ieee14": pn.case14,
        "ieee39": pn.case39,
        "ieee118": pn.case118,
    }
    if case_name not in loaders:
        raise ValueError(f"Unsupported IEEE benchmark: {case_name}")

    net = loaders[case_name]()
    grid = from_pandapower(net, name=case_name)
    grid.metadata["case_name"] = case_name
    grid.metadata["seed"] = seed

    # Partition into contiguous zones.
    zone_map = _partition_connected_zones(grid, n_zones=n_zones)
    for bus in grid.buses:
        bus.zone = zone_map.get(bus.bus_id, "Z0")

    # Assign deterministic 2D layout coordinates via Kamada-Kawai.
    simple_g = grid.to_networkx(include_out_of_service=False, multigraph=False)
    try:
        pos = nx.kamada_kawai_layout(simple_g)
    except Exception:
        pos = nx.spring_layout(simple_g, seed=seed)
    for bus in grid.buses:
        if bus.bus_id in pos:
            bus.x_coord = float(pos[bus.bus_id][0])
            bus.y_coord = float(pos[bus.bus_id][1])

    # Run base AC PF to calibrate realistic finite thermal limits where MATPOWER has huge defaults.
    pf_net = to_pandapower(grid)
    pp.runpp(pf_net, numba=use_numba(), max_iteration=40)
    if len(pf_net.res_ext_grid) > 0:
        eg_p_by_bus = {
            int(pf_net.ext_grid.loc[idx, "bus"]): float(pf_net.res_ext_grid.loc[idx, "p_mw"])
            for idx in pf_net.res_ext_grid.index
        }
        for gen in grid.generators:
            if gen.in_service and gen.is_slack and gen.bus in eg_p_by_bus:
                gen.p_mw = eg_p_by_bus[gen.bus]
    bus_map = grid.bus_map()

    for line in grid.lines:
        if not line.in_service or line.line_id not in pf_net.res_line.index:
            continue
        i_base = max(
            abs(float(pf_net.res_line.loc[line.line_id, "i_from_ka"])),
            abs(float(pf_net.res_line.loc[line.line_id, "i_to_ka"])),
            0.01,
        )
        prior = nearest_voltage_prior(bus_map[line.from_bus].vn_kv)
        # Replace unrealistically high ratings (> 5x base or > 20 kA) or undersized limits causing base overload.
        if line.max_i_ka > 20.0 or line.max_i_ka > 5.0 * max(i_base, prior.max_i_ka):
            line.max_i_ka = max(1.45 * i_base, prior.max_i_ka * 0.5)
        elif i_base / max(line.max_i_ka * line.df * line.parallel, 1e-6) > 0.85:
            line.max_i_ka = max(1.45 * i_base / max(line.df * line.parallel, 1e-3), line.max_i_ka)

    for tr in grid.transformers:
        if tr.in_service and tr.trafo_id in pf_net.res_trafo.index:
            load_pct = float(pf_net.res_trafo.loc[tr.trafo_id, "loading_percent"])
            if math.isfinite(load_pct) and load_pct > 85.0:
                tr.max_loading_percent = max(tr.max_loading_percent, math.ceil(load_pct * 1.25 / 5.0) * 5.0)

    # Assign diverse fuel types and dynamic parameters deterministically, ensuring valid OPF bounds.
    rng = np.random.default_rng(seed)
    fuel_pool = ["nuclear", "coal", "gas", "hydro", "thermal"]
    total_load_p = sum(ld.p_mw for ld in grid.loads if ld.in_service)

    for i, gen in enumerate(grid.generators):
        # Assign fuel loosely by capacity tier (larger units -> nuclear/coal, smaller -> gas/hydro).
        if gen.p_max_mw >= 400.0:
            fuel = "nuclear" if i % 2 == 0 else "coal"
        elif gen.p_max_mw >= 150.0:
            fuel = "coal" if i % 2 == 0 else "gas"
        else:
            fuel = fuel_pool[int(rng.integers(2, len(fuel_pool)))]
        h_s, d_pu, r_pu, xd_pu = FUEL_DYNAMIC_PRIORS[fuel]
        gen.fuel_type = fuel
        gen.inertia_h_s = float(h_s * rng.uniform(0.92, 1.08))
        gen.damping_d = float(d_pu * rng.uniform(0.92, 1.08))
        gen.droop_r = float(r_pu)
        gen.xd_prime_pu = float(xd_pu * rng.uniform(0.95, 1.05))

        if gen.is_slack:
            gen.p_min_mw = min(gen.p_min_mw, -0.25 * total_load_p)
            gen.p_max_mw = max(gen.p_max_mw, 1.25 * total_load_p, gen.p_mw * 1.5, 200.0)
        else:
            gen.p_min_mw = min(gen.p_min_mw, gen.p_mw, 0.0)
            gen.p_max_mw = max(gen.p_max_mw, gen.p_mw * 1.25, 20.0)

        gen.sn_mva = max(gen.sn_mva, gen.p_max_mw * 1.15, abs(gen.p_mw) * 1.15, 50.0)
        gen.q_min_mvar = min(gen.q_min_mvar, -0.6 * gen.sn_mva)
        gen.q_max_mvar = max(gen.q_max_mvar, 0.6 * gen.sn_mva)

        # Ensure strictly positive convex generation cost when missing or flat.
        if gen.cost_c1 <= 0.0 and gen.cost_c2 <= 0.0:
            gen.cost_c1 = 20.0 + float(i % 5) * 3.0
            gen.cost_c2 = 0.01

    return grid


def generate_timeseries_dataset(
    grid: GridModel,
    n_steps: int = 24,
    seed: int = 42,
    inject_nontechnical_zones: dict[str, tuple[float, float]] | None = None,
    planned_outage_steps: dict[int, list[int]] | None = None,
) -> TwinGroundTruthDataset:
    """Generate correlated diurnal snapshots with DLR weather, dispatch, and optional NTL injection.

    `inject_nontechnical_zones` maps zone -> `(a_const_mw, b_prop_load)` so injected
    non-technical loss at step `t` is `a_const_mw + b_prop_load * zone_load_p_mw(t)`.
    """
    rng = np.random.default_rng(seed)
    ntl_cfg = inject_nontechnical_zones or {}
    outage_cfg = planned_outage_steps or {}
    bus_map = grid.bus_map()
    zones = grid.zones()

    # Select candidate non-bridge lines only if outages are requested.
    snapshots: list[GroundTruthSnapshot] = []
    for t in range(n_steps):
        hour = (24.0 * t / max(n_steps, 1)) % 24.0
        # Smooth diurnal load curve (0.72 to 1.12 of base load) plus mild stochastic variation.
        diurnal = 0.90 - 0.16 * math.cos(2.0 * math.pi * (hour - 3.0) / 24.0) + 0.07 * math.sin(4.0 * math.pi * (hour - 8.0) / 24.0)
        load_scale = float(np.clip(diurnal + rng.normal(0.0, 0.03), 0.68, 1.16))

        # Correlated ambient temp (C), wind (m/s), and solar irradiance (W/m^2).
        ambient_temp_c = float(18.0 + 10.0 * math.sin(2.0 * math.pi * (hour - 9.0) / 24.0) + rng.normal(0.0, 1.5))
        wind_speed_ms = float(np.clip(3.2 + 1.8 * math.cos(2.0 * math.pi * (hour - 15.0) / 24.0) + rng.normal(0.0, 0.6), 0.5, 11.0))
        solar_wm2 = float(max(0.0, 850.0 * math.sin(math.pi * (hour - 6.0) / 12.0)) if 6.0 <= hour <= 18.0 else 0.0)

        step_grid = grid.clone()
        outaged = list(outage_cfg.get(t, []))
        for ln in step_grid.lines:
            if ln.line_id in outaged:
                ln.in_service = False

        # Apply heterogeneous nodal load jitter so zonal disaggregation is non-trivial.
        zone_load_p: dict[str, float] = {z: 0.0 for z in zones}
        zone_load_q: dict[str, float] = {z: 0.0 for z in zones}
        for ld in step_grid.loads:
            if not ld.in_service:
                continue
            nodal_factor = load_scale * float(np.clip(1.0 + rng.normal(0.0, 0.05), 0.82, 1.18))
            ld.p_mw *= nodal_factor
            ld.q_mvar *= nodal_factor * float(np.clip(1.0 + rng.normal(0.0, 0.02), 0.94, 1.06))
            z = bus_map[ld.bus].zone
            zone_load_p[z] = zone_load_p.get(z, 0.0) + ld.p_mw
            zone_load_q[z] = zone_load_q.get(z, 0.0) + ld.q_mvar

        # Scale non-slack generation dispatch proportionally to load scale.
        zone_gen_p: dict[str, float] = {z: 0.0 for z in zones}
        for g in step_grid.generators:
            if not g.in_service or g.is_slack:
                continue
            g_scale = load_scale * float(np.clip(1.0 + rng.normal(0.0, 0.02), 0.92, 1.08))
            g.p_mw = float(np.clip(g.p_mw * g_scale, g.p_min_mw, g.p_max_mw))
            z = bus_map[g.bus].zone
            zone_gen_p[z] = zone_gen_p.get(z, 0.0) + g.p_mw

        pf_res = run_ac_power_flow(
            step_grid,
            enforce_q_lims=False,
            ambient_temp_c=ambient_temp_c,
            wind_speed_ms=wind_speed_ms,
        )
        # Fallback without outage if an outage caused divergence.
        if not pf_res.converged and outaged:
            outaged = []
            step_grid_retry = step_grid.clone()
            for ln in step_grid_retry.lines:
                ln.in_service = True
            step_grid = step_grid_retry
            pf_res = run_ac_power_flow(
                step_grid,
                enforce_q_lims=False,
                ambient_temp_c=ambient_temp_c,
                wind_speed_ms=wind_speed_ms,
            )

        # Account for slack generation in zone_gen_p.
        if pf_res.converged:
            slack_gens = [g for g in step_grid.generators if g.is_slack and g.in_service]
            if slack_gens:
                non_slack_tot = sum(zone_gen_p.values())
                slack_p = max(0.0, pf_res.total_gen_p_mw - non_slack_tot)
                z_sl = bus_map[slack_gens[0].bus].zone
                zone_gen_p[z_sl] = zone_gen_p.get(z_sl, 0.0) + slack_p

        zone_ntl: dict[str, float] = {}
        zone_tot_loss: dict[str, float] = {}
        for z in zones:
            a_c, b_p = ntl_cfg.get(z, (0.0, 0.0))
            ntl_val = max(0.0, a_c + b_p * zone_load_p.get(z, 0.0))
            zone_ntl[z] = ntl_val
            zone_tot_loss[z] = pf_res.zone_loss_p_mw.get(z, 0.0) + ntl_val

        snapshots.append(
            GroundTruthSnapshot(
                step_index=t,
                timestamp_label=f"T+{t:02d}h",
                load_scale=load_scale,
                ambient_temp_c=ambient_temp_c,
                wind_speed_ms=wind_speed_ms,
                solar_irradiance_wm2=solar_wm2,
                outaged_lines=outaged,
                grid_state=step_grid,
                pf_result=pf_res,
                zone_load_p_mw=zone_load_p,
                zone_load_q_mvar=zone_load_q,
                zone_gen_p_mw=zone_gen_p,
                zone_nontechnical_loss_mw=zone_ntl,
                zone_total_loss_mw=zone_tot_loss,
            )
        )

    return TwinGroundTruthDataset(
        case_name=grid.name,
        seed=seed,
        base_grid=grid,
        snapshots=snapshots,
        injected_nontechnical_zones=ntl_cfg,
    )
