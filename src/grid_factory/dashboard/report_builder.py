"""JSON-safe multi-physics, observability, and registry snapshot builder for Phase 6 dashboard."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx
from pydantic import BaseModel, Field

from grid_factory.core.schema import GridModel, Provenance
from grid_factory.physics import (
    analyze_frequency_stability,
    analyze_transient_stability,
    compute_jacobian_stability,
    compute_pv_curve,
    compute_qv_curve,
    compute_voltage_stability_indices,
    run_ac_power_flow,
    run_n1_analysis,
    run_opf_analysis,
)
from grid_factory.rl_factory.registry import ModelRegistry
from grid_factory.twin_lab.benchmarks import load_ieee_benchmark


class TopologyNode(BaseModel):
    bus_id: int
    name: str
    vn_kv: float
    zone: str
    bus_type: str
    x: float
    y: float
    vm_pu: float | None = None
    va_deg: float | None = None
    provenance: str
    l_index: float | None = None
    p_load_mw: float = 0.0
    p_gen_mw: float = 0.0


class TopologyBranch(BaseModel):
    branch_key: str
    branch_type: str
    branch_id: int
    from_bus: int
    to_bus: int
    p_from_mw: float = 0.0
    loss_mw: float = 0.0
    loading_pct: float = 0.0
    provenance: str
    r_uncertainty_rel: float = 0.0


class DashboardSnapshot(BaseModel):
    generated_at_utc: str
    case_name: str
    grid_name: str
    summary: dict[str, Any] = Field(default_factory=dict)
    nodes: list[TopologyNode] = Field(default_factory=list)
    branches: list[TopologyBranch] = Field(default_factory=list)
    zone_losses: dict[str, float] = Field(default_factory=dict)
    loss_breakdown: dict[str, float] = Field(default_factory=dict)
    n1_security: dict[str, Any] = Field(default_factory=dict)
    voltage_stability: dict[str, Any] = Field(default_factory=dict)
    dynamic_stability: dict[str, Any] = Field(default_factory=dict)
    opf: dict[str, Any] | None = None
    anomalies: dict[str, Any] | None = None
    registry: dict[str, Any] | None = None
    surrogate: dict[str, Any] | None = None


def _clean_float(val: Any, default: float | None = None, ndigits: int = 5) -> float | None:
    if val is None:
        return default
    try:
        f = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return round(f, ndigits)


def _downsample_xy(xs: list[float], ys: list[float], max_points: int = 80) -> tuple[list[float], list[float]]:
    n = min(len(xs), len(ys))
    if n == 0:
        return [], []
    if n <= max_points:
        return (
            [_clean_float(x, 0.0, 4) or 0.0 for x in xs[:n]],
            [_clean_float(y, 0.0, 4) or 0.0 for y in ys[:n]],
        )
    step = (n - 1) / float(max_points - 1)
    idxs = sorted({min(n - 1, int(round(i * step))) for i in range(max_points)})
    return (
        [_clean_float(xs[i], 0.0, 4) or 0.0 for i in idxs],
        [_clean_float(ys[i], 0.0, 4) or 0.0 for i in idxs],
    )


def _ensure_layout_coords(grid: GridModel, seed: int = 42) -> dict[int, tuple[float, float]]:
    coords: dict[int, tuple[float, float]] = {}
    missing = False
    for b in grid.buses:
        if b.x_coord is not None and b.y_coord is not None and math.isfinite(b.x_coord) and math.isfinite(b.y_coord):
            coords[b.bus_id] = (float(b.x_coord), float(b.y_coord))
        else:
            missing = True
    if not missing and len(coords) == len(grid.buses):
        return coords
    g_nx = grid.to_networkx(include_out_of_service=False, multigraph=False)
    try:
        pos = nx.kamada_kawai_layout(g_nx)
    except Exception:
        pos = nx.spring_layout(g_nx, seed=seed)
    for b in grid.buses:
        if b.bus_id not in coords:
            if b.bus_id in pos:
                coords[b.bus_id] = (float(pos[b.bus_id][0]), float(pos[b.bus_id][1]))
            else:
                coords[b.bus_id] = (0.0, 0.0)
    return coords


def build_dashboard_snapshot(
    grid: GridModel | None = None,
    case_name: str = "ieee39",
    zones: int = 3,
    seed: int = 42,
    registry_dir: str | Path | None = None,
    include_opf: bool = True,
    anomalies: dict[str, Any] | None = None,
    surrogate: dict[str, Any] | None = None,
) -> DashboardSnapshot:
    """Build a complete, JSON-safe snapshot combining topology, physics, stability, OPF, and registry."""
    registry_summary: dict[str, Any] | None = None
    reg_champion_grid: GridModel | None = None
    if registry_dir is not None:
        reg_path = Path(registry_dir)
        if (reg_path / "registry.json").exists():
            reg = ModelRegistry(reg_path)
            registry_summary = reg.export_summary()
            champ = reg.get_champion()
            if champ is not None:
                reg_champion_grid = champ[1]

    if grid is not None:
        work_grid = grid.clone()
    elif reg_champion_grid is not None:
        work_grid = reg_champion_grid
    else:
        if case_name not in ("ieee14", "ieee39", "ieee118"):
            raise ValueError(f"Unsupported case_name: {case_name}")
        work_grid = load_ieee_benchmark(case_name, n_zones=zones, seed=seed)  # type: ignore[arg-type]

    coords = _ensure_layout_coords(work_grid, seed=seed)
    pf = run_ac_power_flow(work_grid)
    top_k_ac = 15 if len(work_grid.lines) > 25 else None
    n1 = run_n1_analysis(work_grid, top_k_ac=top_k_ac)
    jac = compute_jacobian_stability(work_grid)
    vidx = compute_voltage_stability_indices(work_grid)
    pv = compute_pv_curve(work_grid)
    qv_bus = pv.critical_bus if pv.critical_bus is not None else work_grid.buses[0].bus_id
    qv = compute_qv_curve(work_grid, bus_id=qv_bus)
    freq = analyze_frequency_stability(work_grid)
    tr = analyze_transient_stability(work_grid, compute_cct=True)

    opf_payload: dict[str, Any] | None = None
    if include_opf:
        dc_opf = run_opf_analysis(work_grid, mode="dc", objective="cost", compute_lsf=False)
        ac_opf = run_opf_analysis(work_grid, mode="ac", objective="min_loss", compute_lsf=False)
        opf_payload = {
            "dc_converged": bool(dc_opf.converged),
            "dc_total_cost": _clean_float(dc_opf.total_cost, 0.0, 2),
            "ac_converged": bool(ac_opf.converged),
            "base_loss_mw": _clean_float(ac_opf.base_loss_p_mw, 0.0, 3),
            "ac_min_loss_mw": _clean_float(ac_opf.opf_loss_p_mw, 0.0, 3),
            "loss_reduction_mw": _clean_float(ac_opf.loss_reduction_potential_mw, 0.0, 3),
            "congested_lines": [int(x) for x in ac_opf.congested_lines],
            "congested_trafos": [int(x) for x in ac_opf.congested_trafos],
        }

    # Aggregate nodal load & generation.
    p_load_by_bus: dict[int, float] = {}
    p_gen_by_bus: dict[int, float] = {}
    for ld in work_grid.loads:
        if ld.in_service:
            p_load_by_bus[ld.bus] = p_load_by_bus.get(ld.bus, 0.0) + ld.p_mw
    for gen in work_grid.generators:
        if gen.in_service:
            p_gen_by_bus[gen.bus] = p_gen_by_bus.get(gen.bus, 0.0) + gen.p_mw
    for sg in work_grid.static_gens:
        if sg.in_service:
            p_gen_by_bus[sg.bus] = p_gen_by_bus.get(sg.bus, 0.0) + sg.p_mw

    prov_counts: dict[str, int] = {p.value: 0 for p in Provenance}
    nodes: list[TopologyNode] = []
    for b in sorted(work_grid.buses, key=lambda x: x.bus_id):
        prov_counts[b.provenance.value] = prov_counts.get(b.provenance.value, 0) + 1
        x, y = coords.get(b.bus_id, (0.0, 0.0))
        nodes.append(
            TopologyNode(
                bus_id=b.bus_id,
                name=b.name or f"Bus {b.bus_id}",
                vn_kv=_clean_float(b.vn_kv, 0.0, 3) or 0.0,
                zone=b.zone,
                bus_type=b.bus_type,
                x=_clean_float(x, 0.0, 5) or 0.0,
                y=_clean_float(y, 0.0, 5) or 0.0,
                vm_pu=_clean_float(pf.bus_vm_pu.get(b.bus_id), None, 4) if pf.converged else None,
                va_deg=_clean_float(pf.bus_va_deg.get(b.bus_id), None, 3) if pf.converged else None,
                provenance=b.provenance.value,
                l_index=_clean_float(vidx.l_index_by_bus.get(b.bus_id), None, 4) if vidx.converged else None,
                p_load_mw=_clean_float(p_load_by_bus.get(b.bus_id, 0.0), 0.0, 2) or 0.0,
                p_gen_mw=_clean_float(p_gen_by_bus.get(b.bus_id, 0.0), 0.0, 2) or 0.0,
            )
        )

    branches: list[TopologyBranch] = []
    line_loss_sum = 0.0
    for ln in sorted(work_grid.lines, key=lambda x: x.line_id):
        if not ln.in_service:
            continue
        prov_counts[ln.provenance.value] = prov_counts.get(ln.provenance.value, 0) + 1
        loss_mw = _clean_float(pf.line_loss_p_mw.get(ln.line_id, 0.0), 0.0, 4) or 0.0
        line_loss_sum += loss_mw
        branches.append(
            TopologyBranch(
                branch_key=f"line:{ln.line_id}",
                branch_type="line",
                branch_id=ln.line_id,
                from_bus=ln.from_bus,
                to_bus=ln.to_bus,
                p_from_mw=_clean_float(pf.line_p_from_mw.get(ln.line_id, 0.0), 0.0, 2) or 0.0,
                loss_mw=loss_mw,
                loading_pct=_clean_float(pf.line_loading_pct.get(ln.line_id, 0.0), 0.0, 2) or 0.0,
                provenance=ln.provenance.value,
                r_uncertainty_rel=_clean_float(ln.r_uncertainty_rel, 0.0, 3) or 0.0,
            )
        )
    for tr_spec in sorted(work_grid.transformers, key=lambda x: x.trafo_id):
        if not tr_spec.in_service:
            continue
        prov_counts[tr_spec.provenance.value] = prov_counts.get(tr_spec.provenance.value, 0) + 1
        branches.append(
            TopologyBranch(
                branch_key=f"trafo:{tr_spec.trafo_id}",
                branch_type="trafo",
                branch_id=tr_spec.trafo_id,
                from_bus=tr_spec.hv_bus,
                to_bus=tr_spec.lv_bus,
                p_from_mw=_clean_float(pf.trafo_p_hv_mw.get(tr_spec.trafo_id, 0.0), 0.0, 2) or 0.0,
                loss_mw=_clean_float(pf.trafo_loss_p_mw.get(tr_spec.trafo_id, 0.0), 0.0, 4) or 0.0,
                loading_pct=_clean_float(pf.trafo_loading_pct.get(tr_spec.trafo_id, 0.0), 0.0, 2) or 0.0,
                provenance=tr_spec.provenance.value,
                r_uncertainty_rel=0.0,
            )
        )

    vm_vals = [n.vm_pu for n in nodes if n.vm_pu is not None]
    tot_load = float(pf.total_load_p_mw)
    tot_loss = float(pf.total_loss_p_mw)
    loss_pct = (tot_loss / max(abs(tot_load), 1e-6)) * 100.0 if pf.converged else 0.0

    summary = {
        "n_buses": len(nodes),
        "n_lines": sum(1 for br in branches if br.branch_type == "line"),
        "n_trafos": sum(1 for br in branches if br.branch_type == "trafo"),
        "n_zones": len(work_grid.zones()),
        "provenance_counts": prov_counts,
        "pf_converged": bool(pf.converged),
        "solver_method": pf.solver_method,
        "total_gen_p_mw": _clean_float(pf.total_gen_p_mw, 0.0, 2),
        "total_load_p_mw": _clean_float(tot_load, 0.0, 2),
        "total_loss_p_mw": _clean_float(tot_loss, 0.0, 3),
        "loss_pct_of_load": _clean_float(loss_pct, 0.0, 2),
        "balance_mismatch_mw": _clean_float(pf.power_balance_mismatch_mw, 0.0, 8),
        "min_vm_pu": _clean_float(min(vm_vals), None, 4) if vm_vals else None,
        "max_vm_pu": _clean_float(max(vm_vals), None, 4) if vm_vals else None,
    }

    zone_losses = {z: _clean_float(v, 0.0, 4) or 0.0 for z, v in sorted(pf.zone_loss_p_mw.items())}
    loss_breakdown = {
        "line_loss_mw": _clean_float(line_loss_sum, 0.0, 4) or 0.0,
        "trafo_load_loss_mw": _clean_float(pf.trafo_load_loss_p_mw, 0.0, 4) or 0.0,
        "trafo_core_loss_mw": _clean_float(pf.trafo_core_loss_p_mw, 0.0, 4) or 0.0,
        "total_loss_mw": _clean_float(tot_loss, 0.0, 4) or 0.0,
    }

    n1_cases = sorted(
        n1.all_cases if n1.all_cases else n1.worst_cases,
        key=lambda c: (c.islanding, c.severity_score, c.max_line_loading_pct, -c.min_bus_vm_pu),
        reverse=True,
    )
    n1_top = [
        {
            "branch_key": c.branch_key,
            "from_bus": c.from_bus,
            "to_bus": c.to_bus,
            "islanding": bool(c.islanding),
            "converged": bool(c.converged),
            "max_line_loading_pct": _clean_float(c.max_line_loading_pct, 0.0, 2),
            "max_trafo_loading_pct": _clean_float(c.max_trafo_loading_pct, 0.0, 2),
            "min_bus_vm_pu": _clean_float(c.min_bus_vm_pu, 1.0, 4),
            "severity_score": _clean_float(c.severity_score, 0.0, 3),
            "critical": bool(c.critical),
        }
        for c in n1_cases[:10]
    ]
    n1_security = {
        "n_total": n1.n_total_contingencies,
        "n_islanding": n1.n_islanding,
        "n_screened_ac": n1.n_screened_ac,
        "n_critical": n1.n_critical,
        "severity_index": _clean_float(n1.severity_index, 0.0, 3),
        "top_cases": n1_top,
    }

    pv_lam, pv_mon = _downsample_xy(pv.lambdas, pv.monitor_vm_pu, max_points=60)
    _, pv_min = _downsample_xy(pv.lambdas, pv.min_vm_pu, max_points=60)
    qv_v, qv_q = _downsample_xy(qv.vm_pu, qv.q_demand_mvar, max_points=60)

    voltage_stability = {
        "sigma_min_jacobian": _clean_float(jac.sigma_min_jacobian, 0.0, 4),
        "min_eig_reduced_q_jac": _clean_float(jac.min_eig_reduced_q_jac, 0.0, 4),
        "weakest_buses": [int(b) for b in jac.weakest_buses[:6]],
        "max_l_index": _clean_float(vidx.max_l_index, 0.0, 4),
        "max_fvsi": _clean_float(vidx.max_fvsi, 0.0, 4),
        "pv_converged": bool(pv.converged),
        "pv_lambda_max": _clean_float(pv.lambda_max, 0.0, 4),
        "pv_margin_mw": _clean_float(pv.loadability_margin_mw, 0.0, 2),
        "pv_critical_bus": pv.critical_bus,
        "pv_curve": {"lambdas": pv_lam, "monitor_vm_pu": pv_mon, "min_vm_pu": pv_min},
        "qv_converged": bool(qv.converged),
        "qv_bus": int(qv.bus_id),
        "qv_margin_mvar": _clean_float(qv.q_margin_mvar, 0.0, 2),
        "qv_v_critical_pu": _clean_float(qv.v_critical_pu, 1.0, 3),
        "qv_curve": {"vm_pu": qv_v, "q_demand_mvar": qv_q},
    }

    fr_t, fr_f = _downsample_xy(freq.t_s, freq.freq_hz, max_points=80)
    sw_t, sw_a = _downsample_xy(tr.t_s, tr.coi_angle_spread_deg, max_points=80)
    dynamic_stability = {
        "f_nom_hz": _clean_float(freq.f_nom_hz, 50.0, 2),
        "system_inertia_h_s": _clean_float(freq.system_inertia_h_s, 0.0, 3),
        "disturbance_mw": _clean_float(freq.disturbance_p_loss_mw, 0.0, 2),
        "rocof_hz_per_s": _clean_float(freq.rocof_hz_per_s, 0.0, 4),
        "freq_nadir_hz": _clean_float(freq.freq_nadir_hz, 50.0, 4),
        "t_nadir_s": _clean_float(freq.t_nadir_s, 0.0, 3),
        "ufls_risk": bool(freq.ufls_risk),
        "freq_curve": {"t_s": fr_t, "freq_hz": fr_f},
        "cct_s": _clean_float(tr.cct_s, None, 4),
        "transient_stable": bool(tr.stable),
        "max_angle_spread_deg": _clean_float(tr.max_angle_spread_deg, 0.0, 2),
        "min_damping_ratio": _clean_float(tr.small_signal.min_damping_ratio, None, 4) if tr.small_signal.computed else None,
        "dominant_mode_hz": _clean_float(tr.small_signal.dominant_mode_hz, None, 4) if tr.small_signal.computed else None,
        "swing_curve": {"t_s": sw_t, "coi_angle_spread_deg": sw_a},
    }

    return DashboardSnapshot(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        case_name=str(work_grid.metadata.get("case_name", case_name)),
        grid_name=work_grid.name,
        summary=summary,
        nodes=nodes,
        branches=branches,
        zone_losses=zone_losses,
        loss_breakdown=loss_breakdown,
        n1_security=n1_security,
        voltage_stability=voltage_stability,
        dynamic_stability=dynamic_stability,
        opf=opf_payload,
        anomalies=anomalies,
        registry=registry_summary,
        surrogate=surrogate,
    )
