"""N-1 contingency screening using DC PTDF/LODF pre-ranking and exact AC verification."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field

from grid_factory.core.adapters import to_pandapower
from grid_factory.core.schema import GridModel
from grid_factory.physics.power_flow import (
    _solve_pp_with_fallback,
    extract_power_flow_result,
)


@dataclass
class DCShiftFactors:
    branch_keys: list[str]
    branch_from_idx: np.ndarray
    branch_to_idx: np.ndarray
    branch_x_pu: np.ndarray
    branch_limit_mw: np.ndarray
    bus_ids: list[int]
    ptdf: np.ndarray  # shape (n_branch, n_bus)
    lodf: np.ndarray  # shape (n_branch, n_branch)
    base_flow_mw: np.ndarray  # shape (n_branch,)


class ContingencyCaseResult(BaseModel):
    branch_key: str
    branch_type: str
    branch_id: int
    from_bus: int
    to_bus: int
    islanding: bool = False
    converged: bool = True
    lodf_max_loading_pct: float | None = None
    max_line_loading_pct: float = 0.0
    max_trafo_loading_pct: float = 0.0
    min_bus_vm_pu: float = 1.0
    max_bus_vm_pu: float = 1.0
    overloaded_lines: list[int] = Field(default_factory=list)
    overloaded_trafos: list[int] = Field(default_factory=list)
    voltage_violating_buses: list[int] = Field(default_factory=list)
    severity_score: float = 0.0
    critical: bool = False


class N1SecurityReport(BaseModel):
    base_converged: bool
    n_total_contingencies: int = 0
    n_islanding: int = 0
    n_screened_ac: int = 0
    n_converged: int = 0
    n_critical: int = 0
    severity_index: float = 0.0
    critical_branches: list[str] = Field(default_factory=list)
    worst_cases: list[ContingencyCaseResult] = Field(default_factory=list)
    all_cases: list[ContingencyCaseResult] = Field(default_factory=list)


def _branch_reactance_and_limit_mw(grid: GridModel) -> tuple[list[tuple[str, str, int, int, int, float, float]], dict[int, float]]:
    bus_map = grid.bus_map()
    vn_map = {b.bus_id: b.vn_kv for b in grid.buses}
    sn_base = grid.sn_mva
    branches: list[tuple[str, str, int, int, int, float, float]] = []

    for ln in grid.lines:
        if not ln.in_service:
            continue
        vn = vn_map[ln.from_bus]
        z_base = (vn * vn) / sn_base
        x_ohm = ln.x_ohm_per_km * ln.length_km / max(ln.parallel, 1)
        x_pu = x_ohm / max(z_base, 1e-9)
        if abs(x_pu) < 1e-6:
            x_pu = 1e-6 if x_pu >= 0 else -1e-6
        limit_mw = max(math.sqrt(3.0) * vn * ln.max_i_ka * ln.df * ln.parallel, 1.0)
        branches.append((f"line:{ln.line_id}", "line", ln.line_id, ln.from_bus, ln.to_bus, x_pu, limit_mw))

    for tr in grid.transformers:
        if not tr.in_service:
            continue
        vkr = tr.vkr_percent
        vk = tr.vk_percent
        x_pct = math.sqrt(max(vk * vk - vkr * vkr, 1e-4))
        x_pu = (x_pct / 100.0) * (sn_base / max(tr.sn_mva * tr.parallel, 1e-3))
        if abs(x_pu) < 1e-6:
            x_pu = 1e-6
        limit_mw = max(tr.sn_mva * tr.df * tr.parallel * (tr.max_loading_percent / 100.0), 1.0)
        branches.append((f"trafo:{tr.trafo_id}", "trafo", tr.trafo_id, tr.hv_bus, tr.lv_bus, x_pu, limit_mw))

    return branches, vn_map


def _find_true_bridges_multigraph(grid: GridModel) -> set[str]:
    """Identify branch keys whose removal strictly increases connected components.

    Parallel lines/transformers between the same bus pair are NOT bridges.
    """
    mg = grid.to_networkx(include_out_of_service=False, multigraph=True)
    # Count parallel edges per unordered bus pair.
    edge_counts: dict[tuple[int, int], int] = {}
    for u, v, _k in mg.edges(keys=True):
        pair = (u, v) if u <= v else (v, u)
        edge_counts[pair] = edge_counts.get(pair, 0) + 1

    simple_g = nx.Graph()
    simple_g.add_nodes_from(mg.nodes())
    for u, v in edge_counts:
        simple_g.add_edge(u, v)

    bridge_pairs = {(u, v) if u <= v else (v, u) for u, v in nx.bridges(simple_g)}
    islanding_keys: set[str] = set()
    for u, v, key in mg.edges(keys=True):
        pair = (u, v) if u <= v else (v, u)
        if pair in bridge_pairs and edge_counts.get(pair, 0) == 1:
            islanding_keys.add(str(key))
    return islanding_keys


def compute_dc_ptdf_lodf(grid: GridModel) -> DCShiftFactors:
    """Compute DC PTDF, LODF, and base DC branch flows using nodal susceptance matrix."""
    branches, _ = _branch_reactance_and_limit_mw(grid)
    bus_ids = [b.bus_id for b in grid.buses]
    bus_to_idx = {bid: i for i, bid in enumerate(bus_ids)}
    n_bus = len(bus_ids)
    n_br = len(branches)

    slack_idx = 0
    for i, b in enumerate(grid.buses):
        if b.bus_type == "slack":
            slack_idx = i
            break

    branch_keys = [br[0] for br in branches]
    from_idx = np.array([bus_to_idx[br[3]] for br in branches], dtype=int)
    to_idx = np.array([bus_to_idx[br[4]] for br in branches], dtype=int)
    x_pu = np.array([br[5] for br in branches], dtype=float)
    limit_mw = np.array([br[6] for br in branches], dtype=float)
    b_series = 1.0 / x_pu

    # Build incidence matrix A (n_br x n_bus) and B_bus = A^T diag(b) A.
    inc = np.zeros((n_br, n_bus), dtype=float)
    for k in range(n_br):
        inc[k, from_idx[k]] = 1.0
        inc[k, to_idx[k]] = -1.0

    b_f = b_series[:, None] * inc
    b_bus = inc.T @ b_f

    # Reduced B_bus removing slack row/col.
    keep = [i for i in range(n_bus) if i != slack_idx]
    b_red = b_bus[np.ix_(keep, keep)]
    b_red_inv = np.linalg.pinv(b_red)

    b_inv_full = np.zeros((n_bus, n_bus), dtype=float)
    b_inv_full[np.ix_(keep, keep)] = b_red_inv

    ptdf = b_f @ b_inv_full

    # H = PTDF * A^T gives line flow sensitivity to line outage injections.
    h_mat = ptdf @ inc.T
    diag_h = np.diag(h_mat)
    lodf = np.zeros((n_br, n_br), dtype=float)
    for out_k in range(n_br):
        denom = 1.0 - diag_h[out_k]
        if abs(denom) > 1e-6:
            lodf[:, out_k] = h_mat[:, out_k] / denom
            lodf[out_k, out_k] = -1.0

    # Nodal net active power injection (MW) for base DC flows.
    p_inj = np.zeros(n_bus, dtype=float)
    for g in grid.generators:
        if g.in_service and not g.is_slack and g.bus in bus_to_idx:
            p_inj[bus_to_idx[g.bus]] += g.p_mw
    for sg in grid.static_gens:
        if sg.in_service and sg.bus in bus_to_idx:
            p_inj[bus_to_idx[sg.bus]] += sg.p_mw
    for ld in grid.loads:
        if ld.in_service and ld.bus in bus_to_idx:
            p_inj[bus_to_idx[ld.bus]] -= ld.p_mw
    p_inj[slack_idx] -= float(p_inj.sum())

    base_flow_mw = ptdf @ p_inj

    return DCShiftFactors(
        branch_keys=branch_keys,
        branch_from_idx=from_idx,
        branch_to_idx=to_idx,
        branch_x_pu=x_pu,
        branch_limit_mw=limit_mw,
        bus_ids=bus_ids,
        ptdf=ptdf,
        lodf=lodf,
        base_flow_mw=base_flow_mw,
    )


def _lodf_post_contingency_loading(sf: DCShiftFactors, out_idx: int) -> float:
    post_flows = sf.base_flow_mw + sf.lodf[:, out_idx] * sf.base_flow_mw[out_idx]
    post_flows[out_idx] = 0.0
    loadings = np.abs(post_flows) / np.maximum(sf.branch_limit_mw, 1e-3) * 100.0
    return float(np.max(loadings)) if len(loadings) > 0 else 0.0


def run_n1_analysis(
    grid: GridModel,
    thermal_limit_pct: float = 100.0,
    v_min_pu: float = 0.90,
    v_max_pu: float = 1.10,
    top_k_ac: int | None = None,
    include_trafos: bool = True,
) -> N1SecurityReport:
    """Run N-1 security assessment with optional LODF pre-filtering before AC verification."""
    net = to_pandapower(grid)
    ok_base, _method_base, _ = _solve_pp_with_fallback(net, enforce_q_lims=False)
    if not ok_base:
        return N1SecurityReport(base_converged=False)
    base_vm = net.res_bus["vm_pu"].copy()
    base_va = net.res_bus["va_degree"].copy()

    islanding_keys = _find_true_bridges_multigraph(grid)
    sf = compute_dc_ptdf_lodf(grid)
    key_to_sf_idx = {k: i for i, k in enumerate(sf.branch_keys)}

    candidates: list[tuple[str, str, int, int, int, float]] = []
    islanding_cases: list[ContingencyCaseResult] = []

    for ln in grid.lines:
        if not ln.in_service:
            continue
        key = f"line:{ln.line_id}"
        if key in islanding_keys:
            islanding_cases.append(
                ContingencyCaseResult(
                    branch_key=key,
                    branch_type="line",
                    branch_id=ln.line_id,
                    from_bus=ln.from_bus,
                    to_bus=ln.to_bus,
                    islanding=True,
                    converged=False,
                    severity_score=10.0,
                    critical=True,
                )
            )
        else:
            est = _lodf_post_contingency_loading(sf, key_to_sf_idx[key]) if key in key_to_sf_idx else 0.0
            candidates.append((key, "line", ln.line_id, ln.from_bus, ln.to_bus, est))

    if include_trafos:
        for tr in grid.transformers:
            if not tr.in_service:
                continue
            key = f"trafo:{tr.trafo_id}"
            if key in islanding_keys:
                islanding_cases.append(
                    ContingencyCaseResult(
                        branch_key=key,
                        branch_type="trafo",
                        branch_id=tr.trafo_id,
                        from_bus=tr.hv_bus,
                        to_bus=tr.lv_bus,
                        islanding=True,
                        converged=False,
                        severity_score=10.0,
                        critical=True,
                    )
                )
            else:
                est = _lodf_post_contingency_loading(sf, key_to_sf_idx[key]) if key in key_to_sf_idx else 0.0
                candidates.append((key, "trafo", tr.trafo_id, tr.hv_bus, tr.lv_bus, est))

    candidates.sort(key=lambda c: c[5], reverse=True)
    selected = candidates[:top_k_ac] if top_k_ac is not None else candidates

    ac_cases: list[ContingencyCaseResult] = []
    n_converged = 0
    # Keep track of original in_service state so toggling back is exact.
    for key, br_type, br_id, f_bus, t_bus, lodf_est in selected:
        if br_type == "line":
            net.line.at[br_id, "in_service"] = False
        else:
            net.trafo.at[br_id, "in_service"] = False

        net.res_bus["vm_pu"] = base_vm
        net.res_bus["va_degree"] = base_va
        ok_c, method_c, _ = _solve_pp_with_fallback(net, enforce_q_lims=False)
        pf = extract_power_flow_result(grid, net, solver_method=method_c) if ok_c else None

        if br_type == "line":
            net.line.at[br_id, "in_service"] = True
        else:
            net.trafo.at[br_id, "in_service"] = True

        if pf is None or not pf.converged:
            ac_cases.append(
                ContingencyCaseResult(
                    branch_key=key,
                    branch_type=br_type,
                    branch_id=br_id,
                    from_bus=f_bus,
                    to_bus=t_bus,
                    islanding=False,
                    converged=False,
                    lodf_max_loading_pct=lodf_est,
                    severity_score=8.0,
                    critical=True,
                )
            )
            continue

        n_converged += 1
        over_lines = [lid for lid, pct in pf.line_loading_pct.items() if pct > thermal_limit_pct]
        over_trafos = [tid for tid, pct in pf.trafo_loading_pct.items() if pct > thermal_limit_pct]
        volt_viol = [bid for bid, vm in pf.bus_vm_pu.items() if vm < v_min_pu or vm > v_max_pu]

        max_ll = max(pf.line_loading_pct.values(), default=0.0)
        max_tl = max(pf.trafo_loading_pct.values(), default=0.0)
        min_v = min(pf.bus_vm_pu.values(), default=1.0)
        max_v = max(pf.bus_vm_pu.values(), default=1.0)

        thermal_excess = max(0.0, (max(max_ll, max_tl) - thermal_limit_pct) / 25.0)
        volt_excess = (max(0.0, v_min_pu - min_v) + max(0.0, max_v - v_max_pu)) / 0.05
        sev = thermal_excess + volt_excess
        critical = bool(over_lines or over_trafos or volt_viol)

        ac_cases.append(
            ContingencyCaseResult(
                branch_key=key,
                branch_type=br_type,
                branch_id=br_id,
                from_bus=f_bus,
                to_bus=t_bus,
                islanding=False,
                converged=True,
                lodf_max_loading_pct=lodf_est,
                max_line_loading_pct=max_ll,
                max_trafo_loading_pct=max_tl,
                min_bus_vm_pu=min_v,
                max_bus_vm_pu=max_v,
                overloaded_lines=over_lines,
                overloaded_trafos=over_trafos,
                voltage_violating_buses=volt_viol,
                severity_score=sev,
                critical=critical,
            )
        )

    all_cases = sorted([*islanding_cases, *ac_cases], key=lambda c: c.severity_score, reverse=True)
    critical_branches = [c.branch_key for c in all_cases if c.critical]
    severity_index = float(sum(c.severity_score for c in ac_cases)) if ac_cases else 0.0

    return N1SecurityReport(
        base_converged=True,
        n_total_contingencies=len(islanding_cases) + len(candidates),
        n_islanding=len(islanding_cases),
        n_screened_ac=len(ac_cases),
        n_converged=n_converged,
        n_critical=len(critical_branches),
        severity_index=severity_index,
        critical_branches=critical_branches,
        worst_cases=all_cases[:10],
        all_cases=all_cases,
    )
