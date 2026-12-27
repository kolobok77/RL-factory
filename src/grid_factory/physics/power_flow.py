"""AC power flow engine with homotopic fallback, DLR adjustment, and loss breakdown."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandapower as pp
from pydantic import BaseModel, Field

from grid_factory.core.adapters import to_pandapower, use_numba
from grid_factory.core.priors import compute_dlr_adjustments
from grid_factory.core.schema import GridModel

logger = logging.getLogger(__name__)


class PowerFlowResult(BaseModel):
    """Structured results from AC power flow with detailed loss decomposition."""

    converged: bool
    solver_method: str = "none"
    error_message: str | None = None
    bus_vm_pu: dict[int, float] = Field(default_factory=dict)
    bus_va_deg: dict[int, float] = Field(default_factory=dict)
    total_gen_p_mw: float = 0.0
    total_gen_q_mvar: float = 0.0
    total_load_p_mw: float = 0.0
    total_load_q_mvar: float = 0.0
    total_shunt_p_mw: float = 0.0
    total_loss_p_mw: float = 0.0
    total_loss_q_mvar: float = 0.0
    line_loss_p_mw: dict[int, float] = Field(default_factory=dict)
    trafo_loss_p_mw: dict[int, float] = Field(default_factory=dict)
    trafo_core_loss_p_mw: float = 0.0
    trafo_load_loss_p_mw: float = 0.0
    line_loading_pct: dict[int, float] = Field(default_factory=dict)
    trafo_loading_pct: dict[int, float] = Field(default_factory=dict)
    line_p_from_mw: dict[int, float] = Field(default_factory=dict)
    line_q_from_mvar: dict[int, float] = Field(default_factory=dict)
    trafo_p_hv_mw: dict[int, float] = Field(default_factory=dict)
    zone_loss_p_mw: dict[str, float] = Field(default_factory=dict)
    power_balance_mismatch_mw: float = 0.0


def apply_dlr_to_grid(
    grid: GridModel,
    ambient_temp_c: float,
    wind_speed_ms: float,
) -> GridModel:
    """Return a cloned GridModel with line resistance and ampacity adjusted for weather (DLR)."""
    adjusted = grid.clone()
    for line in adjusted.lines:
        r_adj, max_i_adj = compute_dlr_adjustments(
            r_base_ohm_per_km=line.r_ohm_per_km,
            max_i_base_ka=line.max_i_ka,
            ambient_temp_c=ambient_temp_c,
            wind_speed_ms=wind_speed_ms,
        )
        line.r_ohm_per_km = r_adj
        line.max_i_ka = max_i_adj
    return adjusted


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        f = float(value)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _solve_pp_with_fallback(
    net: pp.pandapowerNet,
    enforce_q_lims: bool = False,
    calculate_voltage_angles: bool = True,
) -> tuple[bool, str, str | None]:
    """Run AC power flow with fallback chain: auto -> dc init -> flat init -> homotopic ramp."""
    attempts: list[tuple[str, dict[str, Any]]] = [
        ("nr_auto", {"init": "auto"}),
        ("nr_dc", {"init": "dc"}),
        ("nr_flat", {"init": "flat"}),
    ]
    last_err: str | None = None

    for label, opts in attempts:
        try:
            pp.runpp(
                net,
                algorithm="nr",
                enforce_q_lims=enforce_q_lims,
                calculate_voltage_angles=calculate_voltage_angles,
                numba=use_numba(),
                max_iteration=40,
                tolerance_mva=1e-8,
                **opts,
            )
            if bool(net.converged):
                return True, label, None
        except Exception as exc:
            last_err = f"{label}: {exc}"

    # 5-step homotopic load/gen ramp from 0.5 to 1.0 using warm-start results.
    if len(net.load) > 0:
        orig_load_p = net.load["p_mw"].to_numpy(copy=True)
        orig_load_q = net.load["q_mvar"].to_numpy(copy=True)
        orig_gen_p = net.gen["p_mw"].to_numpy(copy=True) if len(net.gen) > 0 else np.array([])
        orig_sgen_p = net.sgen["p_mw"].to_numpy(copy=True) if len(net.sgen) > 0 else np.array([])
        try:
            ramps = np.linspace(0.5, 1.0, 5)
            for i, scale in enumerate(ramps):
                net.load["p_mw"] = orig_load_p * scale
                net.load["q_mvar"] = orig_load_q * scale
                if len(net.gen) > 0:
                    net.gen["p_mw"] = orig_gen_p * scale
                if len(net.sgen) > 0:
                    net.sgen["p_mw"] = orig_sgen_p * scale
                pp.runpp(
                    net,
                    algorithm="nr",
                    init="flat" if i == 0 else "results",
                    enforce_q_lims=enforce_q_lims if i == len(ramps) - 1 else False,
                    calculate_voltage_angles=calculate_voltage_angles,
                    numba=use_numba(),
                    max_iteration=40,
                    tolerance_mva=1e-8,
                )
                if not bool(net.converged):
                    break
            if bool(net.converged):
                return True, "nr_homotopy", None
        except Exception as exc:
            last_err = f"nr_homotopy: {exc}"
        finally:
            net.load["p_mw"] = orig_load_p
            net.load["q_mvar"] = orig_load_q
            if len(net.gen) > 0:
                net.gen["p_mw"] = orig_gen_p
            if len(net.sgen) > 0:
                net.sgen["p_mw"] = orig_sgen_p

    return False, "failed", last_err or "AC power flow did not converge"


def extract_power_flow_result(
    grid: GridModel,
    net: pp.pandapowerNet,
    solver_method: str,
) -> PowerFlowResult:
    """Extract structured PowerFlowResult from a converged pandapowerNet."""
    bus_map = grid.bus_map()
    bus_vm = {int(idx): _safe_float(val, 1.0) for idx, val in net.res_bus["vm_pu"].items()}
    bus_va = {int(idx): _safe_float(val, 0.0) for idx, val in net.res_bus["va_degree"].items()}

    zone_loss: dict[str, float] = {z: 0.0 for z in grid.zones()}

    line_loss_p: dict[int, float] = {}
    line_loading: dict[int, float] = {}
    line_p_from: dict[int, float] = {}
    line_q_from: dict[int, float] = {}
    total_line_loss_p = 0.0
    total_line_loss_q = 0.0
    line_spec_map = {ln.line_id: ln for ln in grid.lines}

    if len(net.res_line) > 0:
        for idx, row in net.res_line.iterrows():
            lid = int(idx)
            pl = _safe_float(row.get("pl_mw"), 0.0)
            ql = _safe_float(row.get("ql_mvar"), 0.0)
            loading = _safe_float(row.get("loading_percent"), 0.0)
            p_from = _safe_float(row.get("p_from_mw"), 0.0)
            q_from = _safe_float(row.get("q_from_mvar"), 0.0)
            line_loss_p[lid] = pl
            line_loading[lid] = loading
            line_p_from[lid] = p_from
            line_q_from[lid] = q_from
            total_line_loss_p += pl
            total_line_loss_q += ql

            ln = line_spec_map.get(lid)
            if ln is not None and ln.in_service:
                z_from = bus_map[ln.from_bus].zone
                z_to = bus_map[ln.to_bus].zone
                if z_from == z_to:
                    zone_loss[z_from] = zone_loss.get(z_from, 0.0) + pl
                else:
                    zone_loss[z_from] = zone_loss.get(z_from, 0.0) + 0.5 * pl
                    zone_loss[z_to] = zone_loss.get(z_to, 0.0) + 0.5 * pl

    trafo_loss_p: dict[int, float] = {}
    trafo_loading: dict[int, float] = {}
    trafo_p_hv: dict[int, float] = {}
    total_trafo_loss_p = 0.0
    total_trafo_loss_q = 0.0
    trafo_core_loss_p = 0.0
    trafo_spec_map = {tr.trafo_id: tr for tr in grid.transformers}

    if len(net.res_trafo) > 0:
        for idx, row in net.res_trafo.iterrows():
            tid = int(idx)
            pl = _safe_float(row.get("pl_mw"), 0.0)
            ql = _safe_float(row.get("ql_mvar"), 0.0)
            loading = _safe_float(row.get("loading_percent"), 0.0)
            p_hv = _safe_float(row.get("p_hv_mw"), 0.0)
            trafo_loss_p[tid] = pl
            trafo_loading[tid] = loading
            trafo_p_hv[tid] = p_hv
            total_trafo_loss_p += pl
            total_trafo_loss_q += ql

            tr = trafo_spec_map.get(tid)
            if tr is not None and tr.in_service:
                vm_hv = bus_vm.get(tr.hv_bus, 1.0)
                core_loss = min(max(tr.pfe_kw * 1e-3 * (vm_hv**2) * tr.parallel, 0.0), max(pl, 0.0))
                trafo_core_loss_p += core_loss
                z_hv = bus_map[tr.hv_bus].zone
                z_lv = bus_map[tr.lv_bus].zone
                if z_hv == z_lv:
                    zone_loss[z_hv] = zone_loss.get(z_hv, 0.0) + pl
                else:
                    zone_loss[z_hv] = zone_loss.get(z_hv, 0.0) + 0.5 * pl
                    zone_loss[z_lv] = zone_loss.get(z_lv, 0.0) + 0.5 * pl

    total_loss_p = total_line_loss_p + total_trafo_loss_p
    total_loss_q = total_line_loss_q + total_trafo_loss_q
    trafo_load_loss_p = max(0.0, total_trafo_loss_p - trafo_core_loss_p)

    gen_p = (
        (_safe_float(net.res_ext_grid["p_mw"].sum(), 0.0) if len(net.res_ext_grid) > 0 else 0.0)
        + (_safe_float(net.res_gen["p_mw"].sum(), 0.0) if len(net.res_gen) > 0 else 0.0)
        + (_safe_float(net.res_sgen["p_mw"].sum(), 0.0) if len(net.res_sgen) > 0 else 0.0)
    )
    gen_q = (
        (_safe_float(net.res_ext_grid["q_mvar"].sum(), 0.0) if len(net.res_ext_grid) > 0 else 0.0)
        + (_safe_float(net.res_gen["q_mvar"].sum(), 0.0) if len(net.res_gen) > 0 else 0.0)
        + (_safe_float(net.res_sgen["q_mvar"].sum(), 0.0) if len(net.res_sgen) > 0 else 0.0)
    )
    load_p = _safe_float(net.res_load["p_mw"].sum(), 0.0) if len(net.res_load) > 0 else 0.0
    load_q = _safe_float(net.res_load["q_mvar"].sum(), 0.0) if len(net.res_load) > 0 else 0.0
    shunt_p = _safe_float(net.res_shunt["p_mw"].sum(), 0.0) if len(net.res_shunt) > 0 else 0.0

    mismatch_p = gen_p - load_p - shunt_p - total_loss_p

    return PowerFlowResult(
        converged=True,
        solver_method=solver_method,
        bus_vm_pu=bus_vm,
        bus_va_deg=bus_va,
        total_gen_p_mw=gen_p,
        total_gen_q_mvar=gen_q,
        total_load_p_mw=load_p,
        total_load_q_mvar=load_q,
        total_shunt_p_mw=shunt_p,
        total_loss_p_mw=total_loss_p,
        total_loss_q_mvar=total_loss_q,
        line_loss_p_mw=line_loss_p,
        trafo_loss_p_mw=trafo_loss_p,
        trafo_core_loss_p_mw=trafo_core_loss_p,
        trafo_load_loss_p_mw=trafo_load_loss_p,
        line_loading_pct=line_loading,
        trafo_loading_pct=trafo_loading,
        line_p_from_mw=line_p_from,
        line_q_from_mvar=line_q_from,
        trafo_p_hv_mw=trafo_p_hv,
        zone_loss_p_mw=zone_loss,
        power_balance_mismatch_mw=mismatch_p,
    )


def run_ac_power_flow(
    grid: GridModel,
    enforce_q_lims: bool = False,
    ambient_temp_c: float | None = None,
    wind_speed_ms: float | None = None,
) -> PowerFlowResult:
    """Solve AC power flow on a GridModel with optional DLR weather adjustment."""
    work_grid = grid
    if ambient_temp_c is not None and wind_speed_ms is not None:
        work_grid = apply_dlr_to_grid(grid, ambient_temp_c=ambient_temp_c, wind_speed_ms=wind_speed_ms)

    net = to_pandapower(work_grid)
    converged, method, err = _solve_pp_with_fallback(net, enforce_q_lims=enforce_q_lims)
    if not converged:
        return PowerFlowResult(converged=False, solver_method=method, error_message=err)
    return extract_power_flow_result(work_grid, net, solver_method=method)
