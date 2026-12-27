"""Command-line interface for GridFactory analysis and Twin-Lab benchmarking."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Sequence

from grid_factory.dashboard import (
    build_dashboard_snapshot,
    create_dashboard_app,
    export_html_report,
)
from grid_factory.inference import (
    CalibrationConfig,
    run_active_calibration_loop,
)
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
from grid_factory.rl_factory import (
    ModelRegistry,
    SelfImprovementConfig,
    run_self_improvement_loop,
)
from grid_factory.surrogate import (
    LinkCompletionConfig,
    PIGNNConfig,
    complete_hidden_topology,
    generate_surrogate_dataset,
    predict_surrogate_power_flow,
    screen_n1_with_surrogate,
    train_link_predictor,
    train_pi_gnn_surrogate,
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


def _cmd_surrogate(args: argparse.Namespace) -> int:
    grid = load_ieee_benchmark(args.case, n_zones=args.zones, seed=args.seed)
    samples = generate_surrogate_dataset(grid, n_samples=args.n_samples, seed=args.seed)
    cfg = PIGNNConfig(epochs=args.epochs, seed=args.seed)
    model, report = train_pi_gnn_surrogate(samples, config=cfg, val_fraction=0.2)

    # Benchmark inference speedup vs exact pandapower AC PF.
    t0_ac = time.perf_counter()
    ac_pf = run_ac_power_flow(grid)
    ac_ms = (time.perf_counter() - t0_ac) * 1000.0
    gnn_pf = predict_surrogate_power_flow(model, grid)
    speedup = ac_ms / max(gnn_pf.inference_time_ms, 1e-3)

    # N-1 screening overlap vs exact AC non-islanding line contingencies.
    n1_gnn = screen_n1_with_surrogate(model, grid, top_k=10)
    n1_exact = run_n1_analysis(grid, top_k_ac=None if len(grid.lines) <= 40 else 30)
    gnn_top = {r.branch_key for r in n1_gnn.rankings}
    exact_non_isl = sorted(
        [c for c in n1_exact.all_cases if c.branch_type == "line" and not c.islanding],
        key=lambda c: (c.severity_score, c.max_line_loading_pct, -c.min_bus_vm_pu),
        reverse=True,
    )
    exact_top = {c.branch_key for c in exact_non_isl[:10]}
    overlap = len(gnn_top & exact_top) / max(len(exact_top), 1)

    # Self-supervised HiddenLinkGNN training (strictly without GT dropped lines) + physics-gated completion.
    ds = generate_timeseries_dataset(grid, n_steps=args.steps, seed=args.seed)
    problem = apply_mask(ds, MaskConfig(seed=args.seed, drop_line_fraction=args.drop_frac, hidden_zone=grid.zones()[-1]))
    n_cal = max(2, min(args.steps - 1, int(round(args.steps * 2.0 / 3.0))))
    cal_steps = list(range(n_cal))

    link_cfg = LinkCompletionConfig(epochs=max(15, args.epochs // 2), n_mask_trials_per_grid=14, seed=args.seed)
    link_model = train_link_predictor([problem.observed_grid], config=link_cfg)
    comp = complete_hidden_topology(
        problem.observed_grid,
        problem.observations,
        link_model,
        cal_steps=cal_steps,
        config=link_cfg,
    )

    dropped_pairs = {
        (min(ln.from_bus, ln.to_bus), max(ln.from_bus, ln.to_bus))
        for ln in grid.lines
        if ln.line_id in set(problem.dropped_line_ids)
    }
    pred_top_pairs = {(min(p.from_bus, p.to_bus), max(p.from_bus, p.to_bus)) for p in comp.top_predictions}
    top_k_hits = len(dropped_pairs & pred_top_pairs)

    payload = {
        "case": args.case,
        "train_report": report.model_dump(),
        "base_pf_check": {
            "ac_converged": ac_pf.converged,
            "ac_time_ms": round(ac_ms, 2),
            "gnn_time_ms": round(gnn_pf.inference_time_ms, 2),
            "speedup_x": round(speedup, 2),
            "kirchhoff_p_mae_mw": round(gnn_pf.kirchhoff_p_mae_mw, 3),
            "kirchhoff_q_mae_mvar": round(gnn_pf.kirchhoff_q_mae_mvar, 3),
            "gnn_loss_mw": round(gnn_pf.total_loss_p_mw, 3),
            "ac_loss_mw": round(ac_pf.total_loss_p_mw, 3),
        },
        "n1_screening": {
            "n_contingencies": n1_gnn.n_contingencies,
            "gnn_time_ms": round(n1_gnn.total_time_ms, 2),
            "top10_recall": round(overlap, 3),
        },
        "link_completion": {
            "dropped_lines": len(problem.dropped_line_ids),
            "n_candidates_scored": comp.n_candidates_scored,
            "top_k_hits": top_k_hits,
            "accepted_count": len(comp.accepted_lines),
            "initial_obs_cost": round(comp.initial_obs_cost, 4),
            "final_obs_cost": round(comp.final_obs_cost, 4),
        },
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== GridFactory Phase 4 PI-GNN Surrogate: {args.case} (samples={len(samples)}, epochs={args.epochs}) ===")
        print(f"Train        : loss {report.initial_loss:.4f} -> {report.final_loss:.4f}, phys {report.initial_phys_loss:.4f} -> {report.final_phys_loss:.4f} ({report.train_time_s:.1f}s)")
        print(f"Held-out Val : vm_MAE={report.val_vm_mae_pu:.4f} pu, flow_MAE={report.val_flow_mae_mw:.2f} MW, loss_MAPE={report.val_loss_mape_pct:.2f}%")
        print(f"Inference    : AC={ac_ms:.2f} ms vs GNN={gnn_pf.inference_time_ms:.2f} ms ({speedup:.1f}x), Kirchhoff P={gnn_pf.kirchhoff_p_mae_mw:.2f} MW / Q={gnn_pf.kirchhoff_q_mae_mvar:.2f} MVAr")
        print(f"N-1 Screen   : {n1_gnn.n_contingencies} contingencies in {n1_gnn.total_time_ms:.2f} ms, top-10 overlap={overlap:.1%}")
        print(f"Link GNN     : dropped={len(problem.dropped_line_ids)}, scored={comp.n_candidates_scored}, top-{link_cfg.top_k_candidates} hits={top_k_hits}, accepted={len(comp.accepted_lines)}, obs_cost {comp.initial_obs_cost:.3f} -> {comp.final_obs_cost:.3f}")
    return 0


def _cmd_evolve(args: argparse.Namespace) -> int:
    grid = load_ieee_benchmark(args.case, n_zones=args.zones, seed=args.seed)
    ds = generate_timeseries_dataset(grid, n_steps=args.steps, seed=args.seed)
    mask_cfg = MaskConfig(
        seed=args.seed,
        drop_line_fraction=args.drop_frac,
        hidden_zone=grid.zones()[-1],
        active_query_budget=args.budget,
    )
    problem = apply_mask(ds, mask_cfg)

    # 3-way non-overlapping temporal split: train (~50%) / gate (~20%) / external GT test (~30%).
    n_steps = args.steps
    n_test = max(1, int(round(n_steps * 0.30)))
    n_gate = max(1, int(round(n_steps * 0.20)))
    n_train = max(2, n_steps - n_gate - n_test)
    if n_train + n_gate + n_test > n_steps:
        n_test = max(1, n_steps - n_train - n_gate)
    train_steps = list(range(n_train))
    gate_val_steps = list(range(n_train, n_train + n_gate))
    test_steps = list(range(n_train + n_gate, n_steps))
    if not test_steps:
        test_steps = list(gate_val_steps)

    oracle = ActiveQueryOracle(ds, problem, budget=args.budget, seed=args.seed) if args.budget > 0.0 else None
    pretrain_grids = [load_ieee_benchmark("ieee14", n_zones=args.zones, seed=args.seed)] if args.case != "ieee14" else []
    evo_cfg = SelfImprovementConfig(
        n_iterations=args.iterations,
        pretrain_ppo_episodes=24,
        train_surrogate=not args.no_surrogate,
        seed=args.seed,
    )
    report = run_self_improvement_loop(
        problem.observed_grid,
        problem.observations,
        registry_dir=args.registry_dir,
        oracle=oracle,
        train_steps=train_steps,
        gate_val_steps=gate_val_steps,
        pretrain_link_grids=pretrain_grids,
        config=evo_cfg,
    )

    # External Twin-Lab GT evaluation strictly AFTER loop finishes (never visible inside the loop).
    masked_gt = evaluate_candidate_grid(problem.observed_grid, ds, eval_steps=test_steps, include_stability=False)
    champ_gt = evaluate_candidate_grid(report.champion_grid, ds, eval_steps=test_steps, include_stability=False)
    reg_summary = ModelRegistry(args.registry_dir).export_summary()

    flow_red_pct = (
        (masked_gt.all_flow_mae_mw - champ_gt.all_flow_mae_mw) / max(masked_gt.all_flow_mae_mw, 1e-6) * 100.0
    )
    loss_red_pct = (
        (masked_gt.total_loss_mape_pct - champ_gt.total_loss_mape_pct) / max(masked_gt.total_loss_mape_pct, 1e-6) * 100.0
    )

    payload = {
        "case": args.case,
        "registry_dir": args.registry_dir,
        "splits": {"train": train_steps, "gate": gate_val_steps, "test": test_steps},
        "baseline_version": report.baseline_version,
        "champion_version": report.champion_version,
        "n_promotions": report.n_promotions,
        "n_rejections": report.n_rejections,
        "total_budget_spent": round(report.total_budget_spent, 2),
        "baseline_public": report.baseline_public_metrics.model_dump(),
        "champion_public": report.champion_public_metrics.model_dump(),
        "external_gt_masked": masked_gt.model_dump(),
        "external_gt_champion": champ_gt.model_dump(),
        "flow_mae_reduction_pct": round(flow_red_pct, 2),
        "loss_mape_reduction_pct": round(loss_red_pct, 2),
        "iterations": [it.model_dump() for it in report.iterations],
        "registry": reg_summary,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"=== GridFactory Phase 5 RL-Factory: {args.case} "
            f"(train={train_steps}, gate={gate_val_steps}, test={test_steps}) ==="
        )
        for it in report.iterations:
            status = "PROMOTE" if it.promoted else "REJECT "
            print(
                f"  iter {it.iteration}: {it.action:18s} -> v{it.candidate_version} [{status}] "
                f"pub={it.public_score:.4f} cost={it.obs_mismatch_cost:.4f} r={it.reward:+.3f} ({it.elapsed_s:.1f}s) | {it.promotion_reason}"
            )
        print(
            f"Public Gate : v{report.baseline_version} score={report.baseline_public_metrics.public_score:.4f} "
            f"-> v{report.champion_version} score={report.champion_public_metrics.public_score:.4f} "
            f"(promoted={report.n_promotions}, rejected={report.n_rejections}, budget_spent={report.total_budget_spent:.2f})"
        )
        print(
            f"External GT : masked score={masked_gt.composite_score:.4f} (flow={masked_gt.all_flow_mae_mw:.2f} MW, loss={masked_gt.total_loss_mape_pct:.2f}%) "
            f"-> champ score={champ_gt.composite_score:.4f} (flow={champ_gt.all_flow_mae_mw:.2f} MW [{flow_red_pct:+.1f}%], loss={champ_gt.total_loss_mape_pct:.2f}% [{loss_red_pct:+.1f}%])"
        )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    snap = build_dashboard_snapshot(
        case_name=args.case,
        zones=args.zones,
        seed=args.seed,
        registry_dir=args.registry_dir,
        include_opf=not args.no_opf,
    )
    out_path = export_html_report(snap, args.output)
    payload = {
        "case": snap.case_name,
        "output_path": str(out_path),
        "bytes": out_path.stat().st_size,
        "n_buses": snap.summary.get("n_buses"),
        "n_lines": snap.summary.get("n_lines"),
        "total_loss_p_mw": snap.summary.get("total_loss_p_mw"),
        "registry_champion": snap.registry.get("champion_version") if snap.registry else None,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== GridFactory HTML Report Exported: {out_path} ({payload['bytes']:,} bytes) ===")
        print(f"Case={snap.case_name}, buses={payload['n_buses']}, lines={payload['n_lines']}, loss={payload['total_loss_p_mw']} MW, champion={payload['registry_champion']}")
    return 0


def _cmd_dashboard(args: argparse.Namespace) -> int:
    import uvicorn

    app = create_dashboard_app(
        default_case=args.case,
        registry_dir=args.registry_dir,
        include_opf=not args.no_opf,
    )
    uvicorn.run(app, host=args.host, port=args.port)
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

    p_sur = sub.add_parser("surrogate", help="Run Phase 4 PI-GNN surrogate, N-1 screening, and hidden-link completion")
    p_sur.add_argument("--case", choices=["ieee14", "ieee39", "ieee118"], default="ieee39")
    p_sur.add_argument("--zones", type=int, default=3)
    p_sur.add_argument("--n-samples", type=int, default=60)
    p_sur.add_argument("--epochs", type=int, default=40)
    p_sur.add_argument("--steps", type=int, default=9)
    p_sur.add_argument("--drop-frac", type=float, default=0.10)
    p_sur.add_argument("--seed", type=int, default=42)
    p_sur.add_argument("--json", action="store_true")
    p_sur.set_defaults(func=_cmd_surrogate)

    p_ev = sub.add_parser("evolve", help="Run Phase 5 RL-Factory self-improvement loop and versioned registry")
    p_ev.add_argument("--case", choices=["ieee14", "ieee39", "ieee118"], default="ieee39")
    p_ev.add_argument("--zones", type=int, default=3)
    p_ev.add_argument("--steps", type=int, default=9)
    p_ev.add_argument("--drop-frac", type=float, default=0.10)
    p_ev.add_argument("--iterations", type=int, default=4)
    p_ev.add_argument("--budget", type=float, default=5.0)
    p_ev.add_argument("--registry-dir", type=str, default=".grid_factory_registry")
    p_ev.add_argument("--no-surrogate", action="store_true")
    p_ev.add_argument("--seed", type=int, default=42)
    p_ev.add_argument("--json", action="store_true")
    p_ev.set_defaults(func=_cmd_evolve)

    p_rep = sub.add_parser("report", help="Export a self-contained zero-network HTML dashboard report")
    p_rep.add_argument("--case", choices=["ieee14", "ieee39", "ieee118"], default="ieee39")
    p_rep.add_argument("--zones", type=int, default=3)
    p_rep.add_argument("--output", type=str, default="grid_factory_report.html")
    p_rep.add_argument("--registry-dir", type=str, default=None)
    p_rep.add_argument("--no-opf", action="store_true")
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.add_argument("--json", action="store_true")
    p_rep.set_defaults(func=_cmd_report)

    p_dash = sub.add_parser("dashboard", help="Launch interactive FastAPI dashboard server")
    p_dash.add_argument("--case", choices=["ieee14", "ieee39", "ieee118"], default="ieee39")
    p_dash.add_argument("--host", type=str, default="127.0.0.1")
    p_dash.add_argument("--port", type=int, default=8000)
    p_dash.add_argument("--registry-dir", type=str, default=None)
    p_dash.add_argument("--no-opf", action="store_true")
    p_dash.set_defaults(func=_cmd_dashboard)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
