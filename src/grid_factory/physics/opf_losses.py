"""AC/DC OPF, congestion analysis, loss sensitivity factors, and anomalous loss detection."""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandapower as pp
from pydantic import BaseModel, Field

from grid_factory.core.adapters import to_pandapower, use_numba
from grid_factory.core.schema import GridModel
from grid_factory.physics.power_flow import _solve_pp_with_fallback, extract_power_flow_result


class OPFResult(BaseModel):
    converged: bool
    mode: Literal["ac", "dc"] = "dc"
    objective: Literal["cost", "min_loss"] = "cost"
    error_message: str | None = None
    total_cost: float = 0.0
    base_loss_p_mw: float = 0.0
    opf_loss_p_mw: float = 0.0
    loss_reduction_potential_mw: float = 0.0
    bus_lmp_eur_per_mwh: dict[int, float] = Field(default_factory=dict)
    congested_lines: list[int] = Field(default_factory=list)
    congested_trafos: list[int] = Field(default_factory=list)
    gen_dispatch_mw: dict[int, float] = Field(default_factory=dict)
    loss_sensitivity_by_bus: dict[int, float] = Field(default_factory=dict)


class ZoneAnomalyResult(BaseModel):
    zone: str
    classification: Literal["normal", "non_technical_anomaly", "impedance_miscalibration"]
    mean_residual_mw: float
    const_term_mw: float
    linear_coeff: float
    quad_coeff: float
    estimated_nontechnical_mean_mw: float
    z_score: float
    r_squared: float


class AnomalousLossReport(BaseModel):
    zones: list[ZoneAnomalyResult] = Field(default_factory=list)
    flagged_nontechnical_zones: list[str] = Field(default_factory=list)
    flagged_miscalibrated_zones: list[str] = Field(default_factory=list)


def compute_loss_sensitivity_factors(
    grid: GridModel,
    delta_p_mw: float = 1.0,
) -> dict[int, float]:
    """Compute nodal active power Loss Sensitivity Factors dP_loss / dP_load_i."""
    net = to_pandapower(grid)
    ok, method, _err = _solve_pp_with_fallback(net, enforce_q_lims=False)
    if not ok:
        return {}
    base_loss = extract_power_flow_result(grid, net, solver_method=method).total_loss_p_mw
    base_vm = net.res_bus["vm_pu"].copy()
    base_va = net.res_bus["va_degree"].copy()

    # Create one reusable probe load and move its bus? Cleaner: add per-bus temp load or modify p_mw.
    lsf: dict[int, float] = {}
    probe_idx = pp.create_load(net, bus=int(net.bus.index[0]), p_mw=delta_p_mw, q_mvar=0.0, name="_lsf_probe")
    for b_idx in net.bus.index:
        bid = int(b_idx)
        net.load.at[probe_idx, "bus"] = bid
        net.res_bus["vm_pu"] = base_vm
        net.res_bus["va_degree"] = base_va
        try:
            pp.runpp(net, algorithm="nr", init="results", enforce_q_lims=False, numba=use_numba(), max_iteration=20, tolerance_mva=1e-8)
            if bool(net.converged):
                new_loss = float(net.res_line["pl_mw"].sum() + net.res_trafo["pl_mw"].sum())
                # Derivative with respect to load withdrawal (+delta_p load); injection LSF is negative of this.
                lsf[bid] = float((new_loss - base_loss) / delta_p_mw)
        except Exception:
            continue
    return lsf


def _prepare_net_for_opf(net: pp.pandapowerNet, objective: Literal["cost", "min_loss"]) -> None:
    """Ensure finite bus voltage bounds, branch loading limits, gen P/Q limits, and costs."""
    net.bus["min_vm_pu"] = net.bus["min_vm_pu"].fillna(0.90).clip(lower=0.80, upper=0.98)
    net.bus["max_vm_pu"] = net.bus["max_vm_pu"].fillna(1.10).clip(lower=1.02, upper=1.20)

    if len(net.line) > 0:
        if "max_loading_percent" not in net.line.columns:
            net.line["max_loading_percent"] = 100.0
        net.line["max_loading_percent"] = net.line["max_loading_percent"].fillna(100.0).clip(lower=10.0)
    if len(net.trafo) > 0:
        if "max_loading_percent" not in net.trafo.columns:
            net.trafo["max_loading_percent"] = 100.0
        net.trafo["max_loading_percent"] = net.trafo["max_loading_percent"].fillna(100.0).clip(lower=10.0)

    total_load = float(net.load["p_mw"].sum()) if len(net.load) > 0 else 100.0
    if len(net.ext_grid) > 0:
        net.ext_grid["min_p_mw"] = net.ext_grid["min_p_mw"].fillna(-total_load * 0.5)
        net.ext_grid["max_p_mw"] = net.ext_grid["max_p_mw"].fillna(max(total_load * 2.0, 500.0))
        net.ext_grid["min_q_mvar"] = net.ext_grid["min_q_mvar"].fillna(-max(total_load, 300.0))
        net.ext_grid["max_q_mvar"] = net.ext_grid["max_q_mvar"].fillna(max(total_load, 300.0))

    if len(net.gen) > 0:
        net.gen["controllable"] = True
        net.gen["min_p_mw"] = net.gen["min_p_mw"].fillna(0.0)
        net.gen["max_p_mw"] = net.gen["max_p_mw"].fillna(net.gen["p_mw"].clip(lower=10.0) * 1.5)
        net.gen["min_q_mvar"] = net.gen["min_q_mvar"].fillna(-max(total_load * 0.5, 200.0))
        net.gen["max_q_mvar"] = net.gen["max_q_mvar"].fillna(max(total_load * 0.5, 200.0))

    if len(net.sgen) > 0:
        net.sgen["controllable"] = False

    if objective == "min_loss" and len(net.poly_cost) > 0:
        # Minimizing sum(1.0 * P_g) is exact minimum active-power loss for fixed load.
        net.poly_cost["cp0_eur"] = 0.0
        net.poly_cost["cp1_eur_per_mw"] = 1.0
        net.poly_cost["cp2_eur_per_mw2"] = 0.0


def run_opf_analysis(
    grid: GridModel,
    mode: Literal["ac", "dc"] = "dc",
    objective: Literal["cost", "min_loss"] = "cost",
    compute_lsf: bool = True,
    congestion_pct: float = 95.0,
) -> OPFResult:
    """Run DC or AC OPF, quantify congestion, LMPs, loss reduction potential, and LSFs."""
    base_net = to_pandapower(grid)
    base_ok, base_method, _ = _solve_pp_with_fallback(base_net, enforce_q_lims=False)
    base_loss = (
        extract_power_flow_result(grid, base_net, solver_method=base_method).total_loss_p_mw if base_ok else 0.0
    )

    net = to_pandapower(grid)
    _prepare_net_for_opf(net, objective=objective)

    try:
        if mode == "ac":
            pp.runopp(net, calculate_voltage_angles=True, numba=False, init="pf")
        else:
            pp.rundcopp(net, numba=False)
    except Exception as exc:
        return OPFResult(
            converged=False,
            mode=mode,
            objective=objective,
            error_message=str(exc),
            base_loss_p_mw=base_loss,
        )

    if not bool(getattr(net, "OPF_converged", False)):
        return OPFResult(
            converged=False,
            mode=mode,
            objective=objective,
            error_message="OPF solver did not converge",
            base_loss_p_mw=base_loss,
        )

    total_cost = float(net.res_cost) if math.isfinite(float(net.res_cost)) else 0.0
    opf_loss = (
        float(net.res_line["pl_mw"].sum() if len(net.res_line) > 0 else 0.0)
        + float(net.res_trafo["pl_mw"].sum() if len(net.res_trafo) > 0 else 0.0)
    )
    if not math.isfinite(opf_loss):
        opf_loss = 0.0

    # If DC OPF ran, evaluate actual AC losses of the DC-optimal dispatch for an apples-to-apples comparison.
    if mode == "dc" and len(net.res_gen) > 0:
        eval_net = to_pandapower(grid)
        for g_idx, p_val in net.res_gen["p_mw"].items():
            if g_idx in eval_net.gen.index:
                eval_net.gen.at[g_idx, "p_mw"] = float(p_val)
        ok_eval, m_eval, _ = _solve_pp_with_fallback(eval_net, enforce_q_lims=False)
        if ok_eval:
            opf_loss = extract_power_flow_result(grid, eval_net, solver_method=m_eval).total_loss_p_mw

    bus_lmp: dict[int, float] = {}
    if "lam_p" in net.res_bus.columns:
        for idx, val in net.res_bus["lam_p"].items():
            if math.isfinite(float(val)):
                bus_lmp[int(idx)] = float(val)

    congested_lines = (
        [int(idx) for idx, pct in net.res_line["loading_percent"].items() if float(pct) >= congestion_pct]
        if len(net.res_line) > 0
        else []
    )
    congested_trafos = (
        [int(idx) for idx, pct in net.res_trafo["loading_percent"].items() if float(pct) >= congestion_pct]
        if len(net.res_trafo) > 0
        else []
    )
    gen_dispatch = (
        {int(idx): float(val) for idx, val in net.res_gen["p_mw"].items() if math.isfinite(float(val))}
        if len(net.res_gen) > 0
        else {}
    )

    lsf = compute_loss_sensitivity_factors(grid) if compute_lsf and base_ok else {}

    return OPFResult(
        converged=True,
        mode=mode,
        objective=objective,
        total_cost=total_cost,
        base_loss_p_mw=base_loss,
        opf_loss_p_mw=opf_loss,
        loss_reduction_potential_mw=base_loss - opf_loss,
        bus_lmp_eur_per_mwh=bus_lmp,
        congested_lines=congested_lines,
        congested_trafos=congested_trafos,
        gen_dispatch_mw=gen_dispatch,
        loss_sensitivity_by_bus=lsf,
    )


def detect_anomalous_losses(
    predicted_zone_tech_loss_mw: dict[str, list[float]],
    reported_zone_loss_mw: dict[str, list[float]],
    zone_load_p_mw: dict[str, list[float]],
    tech_loss_std_mw: dict[str, float] | None = None,
    z_threshold: float = 2.5,
) -> AnomalousLossReport:
    """Separate non-technical losses (constant/linear excess) from quadratic impedance drift.

    Fits residual `r(t) = reported(t) - predicted_tech(t)` against `[1, P_load(t), P_load(t)^2]`
    with ridge stabilization on centered/scaled load values.
    """
    zone_results: list[ZoneAnomalyResult] = []
    flagged_ntl: list[str] = []
    flagged_mis: list[str] = []

    for zone in sorted(predicted_zone_tech_loss_mw.keys()):
        pred = np.asarray(predicted_zone_tech_loss_mw[zone], dtype=float)
        rep = np.asarray(reported_zone_loss_mw.get(zone, []), dtype=float)
        load = np.asarray(zone_load_p_mw.get(zone, []), dtype=float)
        n = min(len(pred), len(rep), len(load))
        if n < 3:
            continue
        pred, rep, load = pred[:n], rep[:n], load[:n]
        resid = rep - pred
        mean_resid = float(np.mean(resid))

        # Scale baseline uncertainty from explicit std or robust fallback (max 0.35 MW or 8% of predicted loss).
        if tech_loss_std_mw and zone in tech_loss_std_mw:
            sigma = max(float(tech_loss_std_mw[zone]), 0.1)
        else:
            sigma = max(0.35, 0.08 * float(np.mean(np.abs(pred))))
        se_mean = sigma / math.sqrt(n)
        z_score = mean_resid / max(se_mean, 1e-6)

        # Fit r = a + b*P + c*P^2 using normalized x = P / scale for numerical conditioning.
        scale_p = max(float(np.mean(np.abs(load))), 1.0)
        x = load / scale_p
        x_mat = np.column_stack([np.ones(n), x, x * x])
        # Mild ridge penalty avoids blow-up if load has narrow variation.
        reg = np.diag([1e-6, 1e-4, 1e-4])
        coef = np.linalg.solve(x_mat.T @ x_mat + reg, x_mat.T @ resid)
        a_const = float(coef[0])
        b_lin = float(coef[1] / scale_p)
        c_quad = float(coef[2] / (scale_p * scale_p))

        fitted = x_mat @ coef
        ss_res = float(np.sum((resid - fitted) ** 2))
        ss_tot = float(np.sum((resid - mean_resid) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0

        # Compare pure quadratic model (r ~ c * P^2) vs affine model (r ~ a + b * P).
        q_only = np.sum(load * load * resid) / max(float(np.sum(load**4)), 1e-12)
        sse_quad = float(np.sum((resid - q_only * (load * load)) ** 2))
        sse_affine = float(np.sum((resid - (np.column_stack([np.ones(n), x]) @ np.linalg.lstsq(np.column_stack([np.ones(n), x]), resid, rcond=None)[0])) ** 2))

        p_cv = float(np.std(load) / scale_p)
        if z_score >= z_threshold and mean_resid > max(0.5, 0.04 * float(np.mean(np.abs(pred)))):
            # Distinguish pure quadratic scaling (impedance drift) from affine NTL excess.
            # When load varies (CV >= 0.08), compare residual variance explained by P^2 vs (1, P).
            if p_cv >= 0.08 and sse_quad < 0.72 * sse_affine and q_only > 0:
                # Double-check intercept significance: affine fit with near-zero positive intercept favors quad.
                lin_fit = np.linalg.lstsq(np.column_stack([np.ones(n), x]), resid, rcond=None)[0]
                if lin_fit[0] < 0.25 * mean_resid:
                    classification: Literal["normal", "non_technical_anomaly", "impedance_miscalibration"] = (
                        "impedance_miscalibration"
                    )
                    flagged_mis.append(zone)
                else:
                    classification = "non_technical_anomaly"
                    flagged_ntl.append(zone)
            else:
                classification = "non_technical_anomaly"
                flagged_ntl.append(zone)
        else:
            classification = "normal"

        ntl_est = max(0.0, mean_resid) if classification == "non_technical_anomaly" else 0.0
        zone_results.append(
            ZoneAnomalyResult(
                zone=zone,
                classification=classification,
                mean_residual_mw=mean_resid,
                const_term_mw=a_const,
                linear_coeff=b_lin,
                quad_coeff=c_quad,
                estimated_nontechnical_mean_mw=ntl_est,
                z_score=float(z_score),
                r_squared=float(r2),
            )
        )

    return AnomalousLossReport(
        zones=zone_results,
        flagged_nontechnical_zones=flagged_ntl,
        flagged_miscalibrated_zones=flagged_mis,
    )
