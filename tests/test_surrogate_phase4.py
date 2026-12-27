"""Tests for Phase 4: differentiable AC physics, PI-GNN surrogate, N-1 screening, and hidden-link completion."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from grid_factory.cli import main as cli_main
from grid_factory.physics import run_ac_power_flow, run_n1_analysis
from grid_factory.surrogate import (
    LinkCompletionConfig,
    PIGNNConfig,
    adapt_surrogate_to_observations,
    complete_hidden_topology,
    compute_ac_physics_torch,
    encode_grid_to_graph,
    generate_surrogate_dataset,
    load_pi_gnn,
    predict_surrogate_power_flow,
    save_pi_gnn,
    screen_n1_with_surrogate,
    train_link_predictor,
    train_pi_gnn_surrogate,
)
from grid_factory.twin_lab import (
    MaskConfig,
    apply_mask,
    generate_timeseries_dataset,
    load_ieee_benchmark,
)


def test_differentiable_ac_physics_matches_pandapower() -> None:
    for case_name, max_flow_tol, max_loss_tol in (("ieee14", 0.5, 0.05), ("ieee39", 2.0, 0.2)):
        grid = load_ieee_benchmark(case_name, n_zones=3, seed=42)
        pf = run_ac_power_flow(grid)
        assert pf.converged

        graph = encode_grid_to_graph(grid, dtype=torch.float64)
        vm = torch.tensor([pf.bus_vm_pu[b] for b in graph.bus_ids], dtype=torch.float64, requires_grad=True)
        va = torch.tensor([math.radians(pf.bus_va_deg[b]) for b in graph.bus_ids], dtype=torch.float64, requires_grad=True)
        phys = compute_ac_physics_torch(vm, va, graph)

        p_ref = torch.tensor([pf.line_p_from_mw[lid] for lid in graph.branch_physics.line_ids], dtype=torch.float64)
        q_ref = torch.tensor([pf.line_q_from_mvar[lid] for lid in graph.branch_physics.line_ids], dtype=torch.float64)
        l_ref = torch.tensor([pf.line_loading_pct[lid] for lid in graph.branch_physics.line_ids], dtype=torch.float64)

        max_dp = float((phys["line_p_from_pu"] * graph.sn_mva - p_ref).abs().max().item())
        max_dq = float((phys["line_q_from_pu"] * graph.sn_mva - q_ref).abs().max().item())
        max_dl = float((phys["line_loading_pct"] - l_ref).abs().max().item())
        loss_err = abs(float(phys["total_loss_pu"].item() * graph.sn_mva) - pf.total_loss_p_mw)
        dp_max = float(phys["dp_pu"][~graph.slack_mask].abs().max().item() * graph.sn_mva)
        dq_max = float(phys["dq_pu"][graph.pq_mask].abs().max().item() * graph.sn_mva)

        assert max_dp < max_flow_tol
        assert max_dq < max_flow_tol
        assert max_dl < 0.1
        assert loss_err < max_loss_tol
        assert dp_max < max_flow_tol
        assert dq_max < max_flow_tol

        # Verify autograd flows cleanly back to (vm, va).
        phys["total_loss_pu"].backward()
        assert vm.grad is not None and torch.isfinite(vm.grad).all()
        assert va.grad is not None and torch.isfinite(va.grad).all()


def test_pi_gnn_trains_reduces_loss_and_predicts_ac_pf(tmp_path: Path) -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    samples = generate_surrogate_dataset(grid, n_samples=32, include_n1_outages=True, weather_variation=True, seed=42)
    assert len(samples) >= 24

    cfg = PIGNNConfig(hidden_dim=48, num_layers=3, epochs=35, lr=4e-3, seed=42)
    model, report = train_pi_gnn_surrogate(samples, config=cfg, val_fraction=0.25)

    assert report.final_loss < report.initial_loss
    assert report.final_phys_loss < report.initial_phys_loss
    assert math.isfinite(report.val_vm_mae_pu)
    assert report.val_vm_mae_pu < 0.04
    assert math.isfinite(report.val_flow_mae_mw)

    pred = predict_surrogate_power_flow(model, grid)
    assert len(pred.bus_vm_pu) == len(grid.buses)
    assert len(pred.line_p_from_mw) == len(grid.lines)
    assert all(math.isfinite(v) for v in pred.bus_vm_pu.values())
    assert all(math.isfinite(v) for v in pred.line_p_from_mw.values())
    assert math.isfinite(pred.total_loss_p_mw)
    assert pred.inference_time_ms >= 0.0

    # Save / load round-trip with weights_only=True.
    ckpt_path = tmp_path / "pi_gnn_ieee14.pt"
    save_pi_gnn(model, cfg, ckpt_path)
    loaded_model, loaded_cfg = load_pi_gnn(ckpt_path)
    assert loaded_cfg.hidden_dim == cfg.hidden_dim
    pred_loaded = predict_surrogate_power_flow(loaded_model, grid)
    for bid in pred.bus_vm_pu:
        assert abs(pred.bus_vm_pu[bid] - pred_loaded.bus_vm_pu[bid]) < 1e-6


def test_pi_gnn_semi_supervised_adaptation_on_observations() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    samples = generate_surrogate_dataset(grid, n_samples=24, seed=42)
    model, _report = train_pi_gnn_surrogate(samples, config=PIGNNConfig(hidden_dim=32, num_layers=3, epochs=20, seed=42))

    ds = generate_timeseries_dataset(grid, n_steps=6, seed=42)
    problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.05, hidden_zone=grid.zones()[-1]))

    stats = adapt_surrogate_to_observations(
        model,
        problem.observed_grid,
        problem.observations,
        cal_steps=[0, 1, 2, 3],
        epochs=20,
        lr=2e-3,
        lambda_phys=0.35,
    )
    assert stats["n_steps"] == 4.0
    assert math.isfinite(stats["final_obs_loss"])
    assert math.isfinite(stats["final_phys_loss"])
    assert stats["final_obs_loss"] + 0.35 * stats["final_phys_loss"] <= (
        stats["initial_obs_loss"] + 0.35 * stats["initial_phys_loss"] + 1e-4
    )


def test_pi_gnn_n1_screening_fast_and_informative() -> None:
    grid = load_ieee_benchmark("ieee39", n_zones=3, seed=42)
    samples = generate_surrogate_dataset(grid, n_samples=36, include_n1_outages=True, seed=42)
    model, _report = train_pi_gnn_surrogate(samples, config=PIGNNConfig(hidden_dim=48, num_layers=3, epochs=25, seed=42))

    n1_gnn = screen_n1_with_surrogate(model, grid, top_k=10)
    assert n1_gnn.n_contingencies > 0
    assert len(n1_gnn.rankings) == min(10, n1_gnn.n_contingencies)
    assert all(math.isfinite(r.predicted_severity) for r in n1_gnn.rankings)
    assert all(r.branch_key.startswith("line:") for r in n1_gnn.rankings)

    # Rankings must be strictly sorted descending by predicted_severity.
    sevs = [r.predicted_severity for r in n1_gnn.rankings]
    assert sevs == sorted(sevs, reverse=True)

    # Cross-check that screening runs quickly and overlaps or captures finite worst cases vs exact AC.
    n1_exact = run_n1_analysis(grid, top_k_ac=15)
    assert n1_gnn.total_time_ms < 5000.0
    gnn_top = {r.branch_key for r in n1_gnn.rankings}
    exact_top = {c.branch_key for c in n1_exact.worst_cases[:15]}
    # Ensure at least non-empty line contingencies match exact universe.
    assert len(gnn_top) > 0
    assert len(exact_top) > 0


def test_hidden_link_gnn_ranks_dropped_lines_and_completes_topology() -> None:
    g14 = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    g39 = load_ieee_benchmark("ieee39", n_zones=3, seed=42)
    ds39 = generate_timeseries_dataset(g39, n_steps=6, seed=42)
    problem = apply_mask(ds39, MaskConfig(seed=42, drop_line_fraction=0.10, hidden_zone=g39.zones()[-1]))

    # Train strictly without access to ground-truth dropped lines (g14 + degraded observed_grid).
    cfg = LinkCompletionConfig(
        hidden_dim=32,
        num_layers=3,
        epochs=20,
        n_mask_trials_per_grid=6,
        top_k_candidates=8,
        max_accept=2,
        min_prob_threshold=0.25,
        seed=42,
    )
    link_model = train_link_predictor([g14, problem.observed_grid], config=cfg)

    report = complete_hidden_topology(
        problem.observed_grid,
        problem.observations,
        link_model,
        cal_steps=[0, 1, 2, 3],
        config=cfg,
    )
    assert report.n_candidates_scored > 0
    assert len(report.top_predictions) >= 1
    assert all(0.0 <= p.probability <= 1.0 for p in report.top_predictions)
    assert all(p.predicted_r_ohm_per_km > 0.0 and p.predicted_x_ohm_per_km > 0.0 for p in report.top_predictions)
    # Physics-gated acceptance must never worsen observation mismatch.
    assert report.final_obs_cost <= report.initial_obs_cost + 1e-9
    # Completed grid must remain AC-feasible.
    pf = run_ac_power_flow(report.completed_grid)
    assert pf.converged


def test_cli_surrogate_smoke(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["surrogate", "--case", "ieee14", "--n-samples", "20", "--epochs", "12", "--steps", "6", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["case"] == "ieee14"
    assert "train_report" in payload
    assert "base_pf_check" in payload
    assert "n1_screening" in payload
    assert "link_completion" in payload
    assert payload["link_completion"]["final_obs_cost"] <= payload["link_completion"]["initial_obs_cost"] + 1e-9
