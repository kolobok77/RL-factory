"""Out-of-sample candidate grid evaluator against Twin-Lab ground truth."""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, Field

from grid_factory.core.schema import GridModel
from grid_factory.physics.dynamic_stability import analyze_frequency_stability
from grid_factory.physics.power_flow import run_ac_power_flow
from grid_factory.physics.security import run_n1_analysis
from grid_factory.physics.voltage_stability import compute_pv_curve
from grid_factory.twin_lab.benchmarks import TwinGroundTruthDataset


class EvaluationReport(BaseModel):
    n_eval_steps: int
    convergence_rate: float
    all_flow_mae_mw: float = 0.0
    tie_flow_mae_mw: float = 0.0
    voltage_mae_pu: float = 0.0
    total_loss_mae_mw: float = 0.0
    total_loss_mape_pct: float = 0.0
    n1_critical_recall: float | None = None
    n1_critical_f1: float | None = None
    lambda_max_error: float | None = None
    freq_nadir_error_hz: float | None = None
    composite_score: float = 0.0
    details: dict[str, float] = Field(default_factory=dict)


def _scale_grid_to_zone_totals(
    candidate: GridModel,
    target_zone_load_p: dict[str, float],
    target_zone_load_q: dict[str, float],
    target_zone_gen_p: dict[str, float],
) -> GridModel:
    g = candidate.clone()
    bus_map = g.bus_map()

    cur_lp: dict[str, float] = {}
    cur_lq: dict[str, float] = {}
    for ld in g.loads:
        if ld.in_service and ld.bus in bus_map:
            z = bus_map[ld.bus].zone
            cur_lp[z] = cur_lp.get(z, 0.0) + ld.p_mw
            cur_lq[z] = cur_lq.get(z, 0.0) + ld.q_mvar
    for ld in g.loads:
        if ld.in_service and ld.bus in bus_map:
            z = bus_map[ld.bus].zone
            if abs(cur_lp.get(z, 0.0)) > 1e-6 and z in target_zone_load_p:
                ld.p_mw *= target_zone_load_p[z] / cur_lp[z]
            if abs(cur_lq.get(z, 0.0)) > 1e-6 and z in target_zone_load_q:
                ld.q_mvar *= target_zone_load_q[z] / cur_lq[z]

    cur_gp: dict[str, float] = {}
    for gen in g.generators:
        if gen.in_service and gen.bus in bus_map:
            z = bus_map[gen.bus].zone
            cur_gp[z] = cur_gp.get(z, 0.0) + max(gen.p_mw, 0.0)
    for gen in g.generators:
        if gen.in_service and not gen.is_slack and gen.bus in bus_map:
            z = bus_map[gen.bus].zone
            if cur_gp.get(z, 0.0) > 1e-6 and z in target_zone_gen_p:
                # Preserve non-slack share without exceeding generator bounds unnecessarily.
                gen.p_mw = max(gen.p_min_mw, min(gen.p_max_mw, gen.p_mw * (target_zone_gen_p[z] / cur_gp[z])))
    return g


def evaluate_candidate_grid(
    candidate_grid: GridModel,
    ground_truth: TwinGroundTruthDataset,
    eval_steps: list[int] | None = None,
    include_stability: bool = True,
) -> EvaluationReport:
    """Evaluate a reconstructed/calibrated candidate grid against Twin-Lab ground truth."""
    snaps = (
        [s for s in ground_truth.snapshots if s.step_index in set(eval_steps)]
        if eval_steps is not None
        else list(ground_truth.snapshots)
    )
    if not snaps:
        return EvaluationReport(n_eval_steps=0, convergence_rate=0.0, composite_score=0.0)

    gt_bus_map = ground_truth.base_grid.bus_map()
    tie_ids = {
        ln.line_id
        for ln in ground_truth.base_grid.lines
        if gt_bus_map[ln.from_bus].zone != gt_bus_map[ln.to_bus].zone
    }

    flow_errs: list[float] = []
    tie_errs: list[float] = []
    vm_errs: list[float] = []
    loss_errs: list[float] = []
    loss_rel_errs: list[float] = []
    n_conv = 0

    for snap in snaps:
        g_step = _scale_grid_to_zone_totals(
            candidate_grid,
            snap.zone_load_p_mw,
            snap.zone_load_q_mvar,
            snap.zone_gen_p_mw,
        )
        # Apply known public outages that exist in candidate grid.
        out_set = set(snap.outaged_lines)
        for ln in g_step.lines:
            if ln.line_id in out_set:
                ln.in_service = False

        pf = run_ac_power_flow(
            g_step,
            ambient_temp_c=snap.ambient_temp_c,
            wind_speed_ms=snap.wind_speed_ms,
        )
        if not pf.converged:
            continue
        n_conv += 1

        for lid, gt_p in snap.pf_result.line_p_from_mw.items():
            cand_p = pf.line_p_from_mw.get(lid, 0.0)  # Missing line contributes 0 MW flow.
            err = abs(cand_p - gt_p)
            flow_errs.append(err)
            if lid in tie_ids:
                tie_errs.append(err)

        for bid, gt_v in snap.pf_result.bus_vm_pu.items():
            if bid in pf.bus_vm_pu:
                vm_errs.append(abs(pf.bus_vm_pu[bid] - gt_v))

        l_err = abs(pf.total_loss_p_mw - snap.pf_result.total_loss_p_mw)
        loss_errs.append(l_err)
        loss_rel_errs.append(l_err / max(abs(snap.pf_result.total_loss_p_mw), 1e-3) * 100.0)

    conv_rate = n_conv / len(snaps)
    all_flow_mae = float(np.mean(flow_errs)) if flow_errs else 999.0
    tie_flow_mae = float(np.mean(tie_errs)) if tie_errs else all_flow_mae
    vm_mae = float(np.mean(vm_errs)) if vm_errs else 1.0
    loss_mae = float(np.mean(loss_errs)) if loss_errs else 999.0
    loss_mape = float(np.mean(loss_rel_errs)) if loss_rel_errs else 100.0

    n1_recall: float | None = None
    n1_f1: float | None = None
    lam_err: float | None = None
    nadir_err: float | None = None
    gt_flows_abs = [abs(p) for s in snaps for p in s.pf_result.line_p_from_mw.values()]
    gt_flow_scale_mw = max(float(np.mean(gt_flows_abs)) if gt_flows_abs else 25.0, 15.0)
    details: dict[str, float] = {
        "gt_flow_scale_mw": gt_flow_scale_mw,
        "rel_flow_mae_pct": all_flow_mae / gt_flow_scale_mw * 100.0,
    }

    if include_stability and conv_rate > 0.0:
        n_branches = len(ground_truth.base_grid.lines) + len(ground_truth.base_grid.transformers)
        top_k = 15 if n_branches > 25 else None
        cache_key = f"top_k={top_k}"
        if cache_key not in ground_truth.stability_cache:
            gt_n1 = run_n1_analysis(ground_truth.base_grid, top_k_ac=top_k)
            gt_pv = compute_pv_curve(ground_truth.base_grid)
            gt_fr = analyze_frequency_stability(ground_truth.base_grid)
            ground_truth.stability_cache[cache_key] = {
                "gt_crit": sorted(gt_n1.critical_branches),
                "gt_lambda_max": gt_pv.lambda_max if gt_pv.converged else None,
                "gt_nadir_hz": gt_fr.freq_nadir_hz if gt_fr.converged else None,
            }
        gt_ref = ground_truth.stability_cache[cache_key]
        gt_crit = set(gt_ref["gt_crit"])
        gt_lambda_max = gt_ref["gt_lambda_max"]
        gt_nadir_hz = gt_ref["gt_nadir_hz"]

        cand_n1 = run_n1_analysis(candidate_grid, top_k_ac=top_k)
        cand_crit = set(cand_n1.critical_branches)
        if not gt_crit and not cand_crit:
            n1_recall = 1.0
            n1_f1 = 1.0
        elif gt_crit:
            tp = len(gt_crit & cand_crit)
            n1_recall = tp / len(gt_crit)
            prec = tp / len(cand_crit) if cand_crit else 0.0
            n1_f1 = (2 * prec * n1_recall / (prec + n1_recall)) if (prec + n1_recall) > 0 else 0.0
        else:
            n1_recall = 1.0
            n1_f1 = 0.0

        cand_pv = compute_pv_curve(candidate_grid)
        if gt_lambda_max is not None and cand_pv.converged:
            lam_err = abs(cand_pv.lambda_max - gt_lambda_max)
            details["gt_lambda_max"] = gt_lambda_max
            details["cand_lambda_max"] = cand_pv.lambda_max

        cand_fr = analyze_frequency_stability(candidate_grid)
        if gt_nadir_hz is not None and cand_fr.converged:
            nadir_err = abs(cand_fr.freq_nadir_hz - gt_nadir_hz)
            details["gt_nadir_hz"] = gt_nadir_hz
            details["cand_nadir_hz"] = cand_fr.freq_nadir_hz

    # Smooth normalized composite score in [0, 1] (flow term is scale-invariant across grid sizes).
    s_flow = math.exp(-all_flow_mae / (0.45 * gt_flow_scale_mw))
    s_vm = math.exp(-vm_mae / 0.03)
    s_loss = math.exp(-loss_mape / 30.0)
    if include_stability and n1_f1 is not None and lam_err is not None and nadir_err is not None:
        s_lam = math.exp(-lam_err / 0.4)
        s_freq = math.exp(-nadir_err / 0.3)
        composite = conv_rate * (0.28 * s_flow + 0.17 * s_vm + 0.25 * s_loss + 0.12 * n1_f1 + 0.10 * s_lam + 0.08 * s_freq)
    else:
        composite = conv_rate * (0.40 * s_flow + 0.25 * s_vm + 0.35 * s_loss)

    return EvaluationReport(
        n_eval_steps=len(snaps),
        convergence_rate=conv_rate,
        all_flow_mae_mw=all_flow_mae,
        tie_flow_mae_mw=tie_flow_mae,
        voltage_mae_pu=vm_mae,
        total_loss_mae_mw=loss_mae,
        total_loss_mape_pct=loss_mape,
        n1_critical_recall=n1_recall,
        n1_critical_f1=n1_f1,
        lambda_max_error=lam_err,
        freq_nadir_error_hz=nadir_err,
        composite_score=float(max(0.0, min(1.0, composite))),
        details=details,
    )
