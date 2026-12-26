"""Command-line interface for GridFactory analysis and Twin-Lab benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from grid_factory.physics import (
    analyze_frequency_stability,
    analyze_transient_stability,
    compute_jacobian_stability,
    compute_pv_curve,
    compute_qv_curve,
    compute_voltage_stability_indices,
    detect_anomalous_losses,
    run_ac_power_flow,
    run_n1_analysis,
    run_opf_analysis,
)
from grid_factory.inference import (
    CalibrationConfig,
    run_active_calibration_loop,
)
from grid_factory.twin_lab import (
    ActiveQueryOracle,
    MaskConfig,
    apply_mask,
    evaluate_candidate_grid,
    generate_timeseries_dataset,
    load_ieee_benchmark,
)


def _cmd_analyze(args: argparse.Namespace) -> int:
    grid = load_ieee_benchmark(args.case, n_zones=args.zones, seed=args.seed)
    pf = run_ac_power_flow(grid)
    top_k = 20 if len(grid.lines) > 40 else None
    n1 = run_n1_analysis(grid, top_k_ac=top_k)
    jac = compute_jacobian_stability(grid)
    vidx = compute_voltage_stability_indices(grid)
    pv = compute_pv_curve(grid)
    qv_bus = pv.critical_bus if pv.critical_bus is not None else grid.buses[0].bus_id
    qv = compute_qv_curve(grid, bus_id=qv_bus)
    freq = analyze_frequency_stability(grid)
    tr = analyze_transient_stability(grid, compute_cct=True)
    dc_opf = run_opf_analysis(grid, mode="dc", objective="cost", compute_lsf=False)
    ac_opf = run_opf_analysis(grid, mode="ac", objective="min_loss", compute_lsf=False)

    payload = {
        "case": args.case,
        "buses": len(grid.buses),
        "lines": len(grid.lines),
        "transformers": len(grid.transformers),
        "power_flow": {
            "converged": pf.converged,
            "solver_method": pf.solver_method,
            "total_gen_p_mw": round(pf.total_gen_p_mw, 3),
            "total_load_p_mw": round(pf.total_load_p_mw, 3),
            "total_loss_p_mw": round(pf.total_loss_p_mw, 3),
            "trafo_core_loss_p_mw": round(pf.trafo_core_loss_p_mw, 3),
            "trafo_load_loss_p_mw": round(pf.trafo_load_loss_p_mw, 3),
            "balance_mismatch_mw": pf.power_balance_mismatch_mw,
            "min_vm_pu": round(min(pf.bus_vm_pu.values(), default=0.0), 4),
            "max_vm_pu": round(max(pf.bus_vm_pu.values(), default=0.0), 4),
        },
        "n1_security": {
            "total": n1.n_total_contingencies,
            "islanding": n1.n_islanding,
            "screened_ac": n1.n_screened_ac,
            "critical": n1.n_critical,
            "severity_index": round(n1.severity_index, 3),
            "worst_branches": [c.branch_key for c in n1.worst_cases[:5]],
        },
        "voltage_stability": {
            "sigma_min_jacobian": round(jac.sigma_min_jacobian, 4),
            "min_eig_jr": round(jac.min_eig_reduced_q_jac, 4),
            "weakest_buses": jac.weakest_buses[:5],
            "max_l_index": round(vidx.max_l_index, 4),
            "max_fvsi": round(vidx.max_fvsi, 4),
            "pv_lambda_max": round(pv.lambda_max, 4),
            "pv_margin_mw": round(pv.loadability_margin_mw, 2),
            "qv_bus": qv.bus_id,
            "qv_margin_mvar": round(qv.q_margin_mvar, 2),
            "qv_v_crit_pu": round(qv.v_critical_pu, 3),
        },
        "dynamic_stability": {
            "system_inertia_h_s": round(freq.system_inertia_h_s, 3),
            "disturbance_mw": round(freq.disturbance_p_loss_mw, 2),
            "rocof_hz_per_s": round(freq.rocof_hz_per_s, 4),
            "freq_nadir_hz": round(freq.freq_nadir_hz, 4),
            "ufls_risk": freq.ufls_risk,
            "transient_stable_100ms": tr.stable,
            "cct_s": round(tr.cct_s, 4) if tr.cct_s is not None else None,
            "min_damping_ratio": round(tr.small_signal.min_damping_ratio, 4) if tr.small_signal.computed else None,
            "dominant_mode_hz": round(tr.small_signal.dominant_mode_hz, 4) if tr.small_signal.computed else None,
        },
        "opf": {
            "dc_cost_converged": dc_opf.converged,
            "dc_total_cost": round(dc_opf.total_cost, 2),
            "ac_min_loss_converged": ac_opf.converged,
            "base_loss_mw": round(ac_opf.base_loss_p_mw, 3),
            "ac_min_loss_mw": round(ac_opf.opf_loss_p_mw, 3),
            "loss_reduction_mw": round(ac_opf.loss_reduction_potential_mw, 3),
            "congested_lines": ac_opf.congested_lines,
        },
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== GridFactory Analysis: {args.case} ({len(grid.buses)} buses, {len(grid.lines)} lines, {len(grid.transformers)} trafos) ===")
        print(f"AC PF       : converged={pf.converged} ({pf.solver_method}), Gen={pf.total_gen_p_mw:.2f} MW, Load={pf.total_load_p_mw:.2f} MW, Loss={pf.total_loss_p_mw:.3f} MW, mismatch={pf.power_balance_mismatch_mw:.2e} MW")
        print(f"N-1 Security: total={n1.n_total_contingencies}, islanding={n1.n_islanding}, screened_ac={n1.n_screened_ac}, critical={n1.n_critical}, severity={n1.severity_index:.2f}")
        print(f"Voltage Stab: sigma_min(J)={jac.sigma_min_jacobian:.4f}, L_max={vidx.max_l_index:.4f}, FVSI_max={vidx.max_fvsi:.4f}, PV lambda_max={pv.lambda_max:.3f} (+{pv.loadability_margin_mw:.1f} MW), QV(bus {qv.bus_id}) margin={qv.q_margin_mvar:.1f} MVAr")
        print(f"Dynamic Stab: H_sys={freq.system_inertia_h_s:.2f} s, dP={freq.disturbance_p_loss_mw:.1f} MW, RoCoF={freq.rocof_hz_per_s:.3f} Hz/s, nadir={freq.freq_nadir_hz:.3f} Hz, CCT={tr.cct_s:.3f} s" if tr.cct_s is not None else f"Dynamic Stab: H_sys={freq.system_inertia_h_s:.2f} s, nadir={freq.freq_nadir_hz:.3f} Hz, CCT=N/A")
        print(f"OPF         : DC_conv={dc_opf.converged} (cost={dc_opf.total_cost:.2f}), AC_min_loss_conv={ac_opf.converged} (base={ac_opf.base_loss_p_mw:.3f} -> opt={ac_opf.opf_loss_p_mw:.3f} MW, save={ac_opf.loss_reduction_potential_mw:.3f} MW)")
    return 0


def _cmd_benchmark_mask(args: argparse.Namespace) -> int:
    grid = load_ieee_benchmark(args.case, n_zones=args.zones, seed=args.seed)
    ntl_zone = grid.zones()[-1]
    ds = generate_timeseries_dataset(
        grid,
        n_steps=args.steps,
        seed=args.seed,
        inject_nontechnical_zones={ntl_zone: (3.0, 0.008)},
    )
    mask_cfg = MaskConfig(seed=args.seed, drop_line_fraction=args.drop_frac, hidden_zone=ntl_zone)
    problem = apply_mask(ds, mask_cfg)

    gt_eval = evaluate_candidate_grid(grid, ds, include_stability=True)
    masked_eval = evaluate_candidate_grid(problem.observed_grid, ds, include_stability=True)

    # Run anomaly detector comparing ground-truth technical loss prediction vs noisy reported loss.
    pred_tech: dict[str, list[float]] = {z: [] for z in grid.zones()}
    rep_loss: dict[str, list[float]] = {z: [] for z in grid.zones()}
    zone_load: dict[str, list[float]] = {z: [] for z in grid.zones()}
    for snap, obs in zip(ds.snapshots, problem.observations.snapshots):
        for z in grid.zones():
            pred_tech[z].append(snap.pf_result.zone_loss_p_mw.get(z, 0.0))
            rep_loss[z].append(obs.zone_reported_loss_mw.get(z, 0.0))
            zone_load[z].append(obs.zone_load_p_mw.get(z, 0.0))
    anom = detect_anomalous_losses(pred_tech, rep_loss, zone_load)

    payload = {
        "case": args.case,
        "steps": args.steps,
        "hidden_zone": ntl_zone,
        "dropped_lines": len(problem.dropped_line_ids),
        "coarsened_lines": len(problem.coarsened_line_ids),
        "observed_vm_buses": len(problem.observed_vm_buses),
        "observed_flow_lines": len(problem.observed_flow_lines),
        "ground_truth_baseline": gt_eval.model_dump(),
        "masked_baseline": masked_eval.model_dump(),
        "anomaly_detection": anom.model_dump(),
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== Twin-Lab Mask Benchmark: {args.case} ({args.steps} steps, hidden={ntl_zone}) ===")
        print(f"Masked elems : dropped={len(problem.dropped_line_ids)} lines, coarsened={len(problem.coarsened_line_ids)} lines, obs_V={len(problem.observed_vm_buses)}, obs_F={len(problem.observed_flow_lines)}")
        print(f"GT Score     : composite={gt_eval.composite_score:.4f}, flow_MAE={gt_eval.all_flow_mae_mw:.2f} MW, loss_MAPE={gt_eval.total_loss_mape_pct:.2f}%, conv={gt_eval.convergence_rate:.0%}")
        print(f"Masked Score : composite={masked_eval.composite_score:.4f}, flow_MAE={masked_eval.all_flow_mae_mw:.2f} MW, loss_MAPE={masked_eval.total_loss_mape_pct:.2f}%, conv={masked_eval.convergence_rate:.0%}")
        print(f"  Stability  : N-1 F1={masked_eval.n1_critical_f1}, d_lambda_max={masked_eval.lambda_max_error}, d_nadir_Hz={masked_eval.freq_nadir_error_hz}")
        print(f"Anomalies    : injected={ntl_zone}, flagged_ntl={anom.flagged_nontechnical_zones}, flagged_mis={anom.flagged_miscalibrated_zones}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    grid = load_ieee_benchmark(args.case, n_zones=args.zones, seed=args.seed)
    ntl_zone = grid.zones()[-1]
    ds = generate_timeseries_dataset(grid, n_steps=args.steps, seed=args.seed)
    mask_cfg = MaskConfig(
        seed=args.seed,
        drop_line_fraction=args.drop_frac,
        hidden_zone=ntl_zone,
        active_query_budget=max(5.0, args.active_rounds * 2.5),
    )
    problem = apply_mask(ds, mask_cfg)

    n_cal = max(2, min(args.steps - 1, int(round(args.steps * 2.0 / 3.0))))
    cal_steps = list(range(n_cal))
    eval_steps = list(range(n_cal, args.steps))

    oracle = ActiveQueryOracle(ds, problem, seed=args.seed)
    cal_cfg = CalibrationConfig(max_nfev=7 if args.case != "ieee118" else 5)
    act = run_active_calibration_loop(
        problem.observed_grid,
        problem.observations,
        oracle=oracle,
        cal_steps=cal_steps,
        n_rounds=args.active_rounds,
        n_members=args.members,
        seed=args.seed,
        config=cal_cfg,
    )

    masked_eval = evaluate_candidate_grid(problem.observed_grid, ds, eval_steps=eval_steps, include_stability=False)
    init_cal_eval = evaluate_candidate_grid(
        act.initial_ensemble.best_grid(), ds, eval_steps=eval_steps, include_stability=False
    )
    final_eval = evaluate_candidate_grid(act.final_grid, ds, eval_steps=eval_steps, include_stability=False)
    coverage = act.final_ensemble.evaluate_coverage(ds, eval_steps=eval_steps)

    flow_red_pct = (
        (masked_eval.all_flow_mae_mw - final_eval.all_flow_mae_mw)
        / max(masked_eval.all_flow_mae_mw, 1e-6)
        * 100.0
    )
    loss_red_pct = (
        (masked_eval.total_loss_mape_pct - final_eval.total_loss_mape_pct)
        / max(masked_eval.total_loss_mape_pct, 1e-6)
        * 100.0
    )
    queries = [
        {
            "round": r.round_index,
            "type": r.query_executed.query_type,
            "target": r.query_executed.target,
            "cost": r.query_executed.cost,
            "voi_per_cost": round(r.query_executed.voi_per_cost, 3),
        }
        for r in act.rounds
        if r.query_executed is not None
    ]

    payload = {
        "case": args.case,
        "cal_steps": cal_steps,
        "eval_steps": eval_steps,
        "members": args.members,
        "active_rounds": args.active_rounds,
        "budget_spent": round(act.total_budget_spent, 2),
        "queries": queries,
        "masked_baseline": masked_eval.model_dump(),
        "calibrated_initial": init_cal_eval.model_dump(),
        "calibrated_final": final_eval.model_dump(),
        "flow_mae_reduction_pct": round(flow_red_pct, 2),
        "loss_mape_reduction_pct": round(loss_red_pct, 2),
        "coverage": coverage.model_dump(),
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== GridFactory Phase 3 Calibration: {args.case} (cal={cal_steps}, eval={eval_steps}, M={args.members}) ===")
        print(f"Masked Base  : score={masked_eval.composite_score:.4f}, flow_MAE={masked_eval.all_flow_mae_mw:.2f} MW, loss_MAPE={masked_eval.total_loss_mape_pct:.2f}%")
        print(f"Calib Init   : score={init_cal_eval.composite_score:.4f}, flow_MAE={init_cal_eval.all_flow_mae_mw:.2f} MW, loss_MAPE={init_cal_eval.total_loss_mape_pct:.2f}%")
        print(f"Calib+Active : score={final_eval.composite_score:.4f}, flow_MAE={final_eval.all_flow_mae_mw:.2f} MW, loss_MAPE={final_eval.total_loss_mape_pct:.2f}%")
        print(f"Reduction    : flow_MAE={flow_red_pct:+.1f}%, loss_MAPE={loss_red_pct:+.1f}%")
        print(f"CI90 Coverage: flow={coverage.flow_ci90_coverage:.1%}, vm={coverage.voltage_ci90_coverage:.1%}, loss={coverage.total_loss_ci90_coverage:.1%}")
        print(f"Active Query : spent={act.total_budget_spent:.2f}, executed={queries}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="grid-factory", description="GridFactory power-grid analysis & Twin-Lab CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_an = sub.add_parser("analyze", help="Run full multi-physics analysis on an IEEE benchmark")
    p_an.add_argument("--case", choices=["ieee14", "ieee39", "ieee118"], default="ieee39")
    p_an.add_argument("--zones", type=int, default=3)
    p_an.add_argument("--seed", type=int, default=42)
    p_an.add_argument("--json", action="store_true")
    p_an.set_defaults(func=_cmd_analyze)

    p_bm = sub.add_parser("benchmark-mask", help="Run Twin-Lab partial-observability masking benchmark")
    p_bm.add_argument("--case", choices=["ieee14", "ieee39", "ieee118"], default="ieee39")
    p_bm.add_argument("--steps", type=int, default=12)
    p_bm.add_argument("--zones", type=int, default=3)
    p_bm.add_argument("--drop-frac", type=float, default=0.12)
    p_bm.add_argument("--seed", type=int, default=42)
    p_bm.add_argument("--json", action="store_true")
    p_bm.set_defaults(func=_cmd_benchmark_mask)

    p_cal = sub.add_parser("calibrate", help="Run Phase 3 calibration, ensemble UQ, and active sensing")
    p_cal.add_argument("--case", choices=["ieee14", "ieee39", "ieee118"], default="ieee39")
    p_cal.add_argument("--steps", type=int, default=12)
    p_cal.add_argument("--zones", type=int, default=3)
    p_cal.add_argument("--drop-frac", type=float, default=0.12)
    p_cal.add_argument("--members", type=int, default=4)
    p_cal.add_argument("--active-rounds", type=int, default=2)
    p_cal.add_argument("--seed", type=int, default=42)
    p_cal.add_argument("--json", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
