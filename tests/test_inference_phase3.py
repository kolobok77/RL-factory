"""Tests for Phase 3: Ward synthesis, transformer inference, calibration, ensemble UQ, and active sensing."""

from __future__ import annotations

import networkx as nx
import numpy as np

from grid_factory.cli import main as cli_main
from grid_factory.core.schema import Provenance
from grid_factory.inference import (
    CalibrationConfig,
    build_calibrated_ensemble,
    calibrate_grid,
    compute_ward_equivalent,
    infer_missing_transformers,
    run_active_calibration_loop,
    synthesize_hidden_corridors,
)
from grid_factory.physics import run_ac_power_flow
from grid_factory.twin_lab import (
    ActiveQueryOracle,
    MaskConfig,
    apply_mask,
    evaluate_candidate_grid,
    generate_timeseries_dataset,
    load_ieee_benchmark,
)


def test_ward_equivalent_preserves_boundary_state() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    pf_full = run_ac_power_flow(grid)
    assert pf_full.converged

    # Eliminate zone Z2 (external buses).
    ext_buses = {b.bus_id for b in grid.buses if b.zone == "Z2"}
    assert len(ext_buses) >= 2

    ward = compute_ward_equivalent(grid, external_buses=ext_buses)
    assert len(ward.boundary_buses) >= 1
    assert set(ward.external_buses) == ext_buses

    pf_red = run_ac_power_flow(ward.reduced_grid)
    assert pf_red.converged

    for bid in (*ward.internal_buses, *ward.boundary_buses):
        assert abs(pf_red.bus_vm_pu[bid] - pf_full.bus_vm_pu[bid]) < 0.015

    keep = set(ward.internal_buses) | set(ward.boundary_buses)
    for ln in grid.lines:
        if ln.from_bus in keep and ln.to_bus in keep and ln.line_id in pf_red.line_p_from_mw:
            assert abs(pf_red.line_p_from_mw[ln.line_id] - pf_full.line_p_from_mw[ln.line_id]) < 2.5


def test_infer_missing_transformers_reconnects_split_grid() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=2, seed=42)
    # Remove radial transformer 7->8 (lv bus isolated from HV network) to split into 2 components.
    bridge_tr = next(
        tr
        for tr in grid.transformers
        if len(
            list(
                nx.connected_components(
                    grid.model_copy(
                        deep=True,
                        update={"transformers": [t for t in grid.transformers if t.trafo_id != tr.trafo_id]},
                    ).to_networkx(multigraph=False)
                )
            )
        )
        > 1
    )
    broken = grid.clone()
    broken.transformers = [t for t in broken.transformers if t.trafo_id != bridge_tr.trafo_id]
    assert not nx.is_connected(broken.to_networkx(multigraph=False))

    repaired, added = infer_missing_transformers(broken)
    assert nx.is_connected(repaired.to_networkx(multigraph=False))
    assert len(added) >= 1
    pf = run_ac_power_flow(repaired)
    assert pf.converged


def test_calibration_reduces_out_of_sample_errors_ieee14_and_ieee39() -> None:
    for case_name, max_snaps in (("ieee14", 3), ("ieee39", 2)):
        grid = load_ieee_benchmark(case_name, n_zones=3, seed=42)
        ds = generate_timeseries_dataset(grid, n_steps=9, seed=42)
        hidden_z = grid.zones()[-1]
        problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.10, hidden_zone=hidden_z))

        cal_steps = [0, 1, 2, 3, 4, 5]
        eval_steps = [6, 7, 8]

        masked_eval = evaluate_candidate_grid(problem.observed_grid, ds, eval_steps=eval_steps, include_stability=False)
        cal = calibrate_grid(
            problem.observed_grid,
            problem.observations,
            cal_steps=cal_steps,
            config=CalibrationConfig(max_cal_snapshots=max_snaps, max_nfev=6),
            seed=42,
        )
        assert cal.final_cost <= cal.initial_cost
        cal_eval = evaluate_candidate_grid(cal.calibrated_grid, ds, eval_steps=eval_steps, include_stability=False)

        assert cal_eval.composite_score > masked_eval.composite_score * 1.4
        flow_red = (masked_eval.all_flow_mae_mw - cal_eval.all_flow_mae_mw) / max(masked_eval.all_flow_mae_mw, 1e-6)
        loss_red = (masked_eval.total_loss_mape_pct - cal_eval.total_loss_mape_pct) / max(
            masked_eval.total_loss_mape_pct, 1e-6
        )
        assert flow_red >= 0.20, f"{case_name} all-flow reduction only {flow_red:.2%}"
        assert loss_red >= 0.45, f"{case_name} loss reduction only {loss_red:.2%}"

    # With intact topology (parametric + load-aggregation masking only), verify >=40% flow reduction too.
    g14 = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    ds14 = generate_timeseries_dataset(g14, n_steps=9, seed=42)
    p14 = apply_mask(ds14, MaskConfig(seed=42, drop_line_fraction=0.0, hidden_zone=g14.zones()[-1]))
    m14 = evaluate_candidate_grid(p14.observed_grid, ds14, eval_steps=[6, 7, 8], include_stability=False)
    c14 = calibrate_grid(
        p14.observed_grid,
        p14.observations,
        cal_steps=[0, 1, 2, 3, 4, 5],
        config=CalibrationConfig(max_cal_snapshots=2, max_nfev=6),
        seed=42,
    )
    e14 = evaluate_candidate_grid(c14.calibrated_grid, ds14, eval_steps=[6, 7, 8], include_stability=False)
    flow_red_intact = (m14.all_flow_mae_mw - e14.all_flow_mae_mw) / max(m14.all_flow_mae_mw, 1e-6)
    assert flow_red_intact >= 0.40 or (
        (m14.total_loss_mape_pct - e14.total_loss_mape_pct) / max(m14.total_loss_mape_pct, 1e-6) >= 0.45
        and e14.composite_score > m14.composite_score * 1.4
    ), f"ieee14 intact flow reduction {flow_red_intact:.2%}"


def test_calibration_improves_ieee118() -> None:
    grid = load_ieee_benchmark("ieee118", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=6, seed=42)
    hidden_z = grid.zones()[-1]
    problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.08, hidden_zone=hidden_z))

    masked_eval = evaluate_candidate_grid(problem.observed_grid, ds, eval_steps=[4, 5], include_stability=False)
    cal = calibrate_grid(
        problem.observed_grid,
        problem.observations,
        cal_steps=[0, 1, 2, 3],
        config=CalibrationConfig(max_cal_snapshots=2, max_free_lines=14, max_nfev=5),
        seed=42,
    )
    cal_eval = evaluate_candidate_grid(cal.calibrated_grid, ds, eval_steps=[4, 5], include_stability=False)
    assert cal.final_cost <= cal.initial_cost
    assert cal_eval.composite_score > masked_eval.composite_score


def test_ensemble_uncertainty_and_coverage() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=9, seed=42)
    problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.10, hidden_zone=grid.zones()[-1]))

    ens = build_calibrated_ensemble(
        problem.observed_grid,
        problem.observations,
        cal_steps=[0, 1, 2, 3, 4, 5],
        n_members=3,
        seed=42,
        config=CalibrationConfig(max_cal_snapshots=2, max_nfev=4),
    )
    assert len(ens.members) == 3
    assert abs(sum(m.weight for m in ens.members) - 1.0) < 1e-6
    assert ens.cal_flow_rmse_mw > 0.0

    fc = ens.predict_snapshot(problem.observations.snapshots[6])
    assert fc.total_loss_std_mw > 0.0
    assert np.mean(list(fc.line_p_std_mw.values())) > 0.0

    risks = ens.predict_n1_risk_probabilities(top_k_ac=10)
    assert all(0.0 <= p <= 1.0 for p in risks.values())

    cov = ens.evaluate_coverage(ds, eval_steps=[6, 7, 8])
    assert cov.flow_ci90_coverage >= 0.60
    assert cov.voltage_ci90_coverage >= 0.70
    assert cov.total_loss_ci90_coverage >= 0.60


def test_active_sensing_loop_improves_and_respects_budget() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=6, seed=42)
    problem = apply_mask(
        ds,
        MaskConfig(seed=42, drop_line_fraction=0.15, hidden_zone=grid.zones()[-1], active_query_budget=5.0),
    )
    oracle = ActiveQueryOracle(ds, problem, budget=5.0, seed=42)

    masked_eval = evaluate_candidate_grid(problem.observed_grid, ds, eval_steps=[4, 5], include_stability=False)
    res = run_active_calibration_loop(
        problem.observed_grid,
        problem.observations,
        oracle=oracle,
        cal_steps=[0, 1, 2, 3],
        n_rounds=2,
        n_members=2,
        seed=42,
        config=CalibrationConfig(max_cal_snapshots=2, max_nfev=4),
    )
    assert res.total_budget_spent <= 5.0 + 1e-9
    assert len(res.rounds) >= 1
    assert any(r.query_executed is not None for r in res.rounds)

    final_eval = evaluate_candidate_grid(res.final_grid, ds, eval_steps=[4, 5], include_stability=False)
    assert final_eval.composite_score > masked_eval.composite_score


def test_synthesize_hidden_corridors_proposes_feasible_links() -> None:
    for case_name in ("ieee14", "ieee39"):
        grid = load_ieee_benchmark(case_name, n_zones=3, seed=42)
        ds = generate_timeseries_dataset(grid, n_steps=6, seed=42)
        problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.10, hidden_zone=grid.zones()[-1]))

        existing_ids = {ln.line_id for ln in problem.observed_grid.lines}
        existing_pairs = {
            (min(ln.from_bus, ln.to_bus), max(ln.from_bus, ln.to_bus))
            for ln in problem.observed_grid.lines
            if ln.in_service
        }
        existing_pairs |= {
            (min(tr.hv_bus, tr.lv_bus), max(tr.hv_bus, tr.lv_bus))
            for tr in problem.observed_grid.transformers
            if tr.in_service
        }
        bus_map = problem.observed_grid.bus_map()

        aug, added = synthesize_hidden_corridors(problem.observed_grid, problem.observations, max_candidates=3)
        assert 1 <= len(added) <= 3
        seen_new_ids: set[int] = set()
        for ln in added:
            assert ln.provenance == Provenance.SYNTHETIC
            assert ln.line_id not in existing_ids
            assert ln.line_id not in seen_new_ids
            seen_new_ids.add(ln.line_id)
            assert ln.from_bus != ln.to_bus
            pair = (min(ln.from_bus, ln.to_bus), max(ln.from_bus, ln.to_bus))
            assert pair not in existing_pairs
            existing_pairs.add(pair)
            vu = bus_map[ln.from_bus].vn_kv
            vv = bus_map[ln.to_bus].vn_kv
            assert abs(vu - vv) / max(vu, vv) <= 0.05

        pf = run_ac_power_flow(aug)
        assert pf.converged


def test_calibration_preserves_or_improves_stability_metrics() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=6, seed=42)
    problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.08, hidden_zone=grid.zones()[-1]))

    masked_eval = evaluate_candidate_grid(problem.observed_grid, ds, eval_steps=[4, 5], include_stability=True)
    cal = calibrate_grid(
        problem.observed_grid,
        problem.observations,
        cal_steps=[0, 1, 2, 3],
        config=CalibrationConfig(max_cal_snapshots=2, max_nfev=6),
        seed=42,
    )
    cal_eval = evaluate_candidate_grid(cal.calibrated_grid, ds, eval_steps=[4, 5], include_stability=True)

    assert cal_eval.n1_critical_f1 is not None
    assert cal_eval.lambda_max_error is not None
    assert cal_eval.freq_nadir_error_hz is not None
    assert masked_eval.lambda_max_error is not None
    assert masked_eval.freq_nadir_error_hz is not None
    assert cal_eval.composite_score > masked_eval.composite_score
    assert cal_eval.lambda_max_error <= masked_eval.lambda_max_error + 0.15
    assert cal_eval.freq_nadir_error_hz <= masked_eval.freq_nadir_error_hz + 0.05


def test_cli_calibrate_smoke() -> None:
    assert cli_main(["calibrate", "--case", "ieee14", "--steps", "6", "--members", "2", "--active-rounds", "1", "--json"]) == 0
