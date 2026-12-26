"""Tests for Twin-Lab datasets, masking operators, ActiveQueryOracle, evaluator, and CLI."""

from __future__ import annotations

import networkx as nx
import pytest

from grid_factory.cli import main as cli_main
from grid_factory.twin_lab import (
    ActiveQueryOracle,
    MaskConfig,
    apply_mask,
    evaluate_candidate_grid,
    generate_timeseries_dataset,
    load_ieee_benchmark,
)


def test_twin_lab_dataset_deterministic_and_converged() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    ds1 = generate_timeseries_dataset(grid, n_steps=12, seed=42)
    ds2 = generate_timeseries_dataset(grid, n_steps=12, seed=42)

    assert len(ds1.snapshots) == 12
    assert all(s.pf_result.converged for s in ds1.snapshots)
    assert ds1.snapshots[0].pf_result.total_loss_p_mw == ds2.snapshots[0].pf_result.total_loss_p_mw


def test_masking_preserves_connectivity_and_degrades_score() -> None:
    grid = load_ieee_benchmark("ieee39", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=10, seed=42)
    cfg = MaskConfig(seed=42, drop_line_fraction=0.15, hidden_zone="Z2")
    problem = apply_mask(ds, cfg)

    # Observed grid must remain connected after line drops.
    mg = problem.observed_grid.to_networkx(include_out_of_service=False, multigraph=True)
    assert nx.is_connected(mg)
    assert len(problem.dropped_line_ids) > 0
    assert len(problem.coarsened_line_ids) > 0

    gt_report = evaluate_candidate_grid(grid, ds, include_stability=True)
    masked_report = evaluate_candidate_grid(problem.observed_grid, ds, include_stability=True)
    assert gt_report.composite_score > 0.90
    assert masked_report.composite_score < gt_report.composite_score
    assert masked_report.all_flow_mae_mw > gt_report.all_flow_mae_mw


def test_active_query_oracle_enforces_budget() -> None:
    grid = load_ieee_benchmark("ieee39", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=6, seed=42)
    cfg = MaskConfig(seed=42, drop_line_fraction=0.15, hidden_zone="Z2", active_query_budget=3.0)
    problem = apply_mask(ds, cfg)
    oracle = ActiveQueryOracle(ds, problem)

    shares = oracle.query_zone_load_proxies("Z2")
    assert len(shares) > 0
    assert abs(sum(shares.values()) - 1.0) < 1e-6

    ln = oracle.query_line_specs(problem.coarsened_line_ids[0])
    assert ln.r_uncertainty_rel <= 0.05

    # Remaining budget is 0.5 < 1.0; next query must fail.
    with pytest.raises(ValueError, match="Insufficient query budget"):
        oracle.query_bus_voltage_sensor(grid.buses[0].bus_id)


def test_cli_smoke() -> None:
    assert cli_main(["analyze", "--case", "ieee14", "--json"]) == 0
    assert cli_main(["benchmark-mask", "--case", "ieee14", "--steps", "6", "--json"]) == 0
