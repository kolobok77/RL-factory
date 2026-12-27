"""Tests for Phase 5 RL-Factory: model registry, sep-CMA-ES, MAP-Elites, PPO, self-improvement loop, and CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from grid_factory.cli import main as cli_main
from grid_factory.rl_factory import (
    CMAESConfig,
    ImprovementAction,
    MAPElitesConfig,
    ModelRegistry,
    NUM_ACTIONS,
    PPOConfig,
    PPOController,
    PromotionGateConfig,
    PublicHoldoutMetrics,
    SelfImprovementConfig,
    build_controller_state,
    evaluate_public_holdout,
    load_ppo_policy,
    pretrain_ppo_policy,
    run_cma_es_refinement,
    run_map_elites_search,
    run_self_improvement_loop,
    save_ppo_policy,
)
from grid_factory.twin_lab import (
    ActiveQueryOracle,
    MaskConfig,
    apply_mask,
    evaluate_candidate_grid,
    generate_timeseries_dataset,
    load_ieee_benchmark,
)


def test_model_registry_promotion_gate_and_rollback(tmp_path: Path) -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    reg_dir = tmp_path / "reg"
    reg = ModelRegistry(reg_dir)

    m_base = PublicHoldoutMetrics(
        n_eval_steps=2, convergence_rate=1.0, obs_flow_mae_mw=20.0, obs_vm_mae_pu=0.02, obs_zone_loss_mape_pct=40.0, obs_mismatch_cost=10.0, public_score=0.40
    )
    r1, d1 = reg.register_candidate(grid, m_base, source="baseline")
    assert d1.promoted and r1.version == 1 and r1.is_champion

    # Worse candidate must be rejected.
    m_worse = PublicHoldoutMetrics(
        n_eval_steps=2, convergence_rate=1.0, obs_flow_mae_mw=25.0, obs_vm_mae_pu=0.025, obs_zone_loss_mape_pct=45.0, obs_mismatch_cost=12.0, public_score=0.35
    )
    r2, d2 = reg.register_candidate(grid, m_worse, source="bad_mutation")
    assert not d2.promoted and d2.champion_version == 1 and not r2.is_champion

    # Improved candidate passing VM regression & convergence gates must be promoted.
    m_better = PublicHoldoutMetrics(
        n_eval_steps=2, convergence_rate=1.0, obs_flow_mae_mw=12.0, obs_vm_mae_pu=0.015, obs_zone_loss_mape_pct=22.0, obs_mismatch_cost=5.5, public_score=0.58
    )
    r3, d3 = reg.register_candidate(grid, m_better, source="physics_calibrate", gate_config=PromotionGateConfig())
    assert d3.promoted and d3.champion_version == 3 and r3.is_champion

    # Non-converged candidate rejected even with high score claim.
    m_nc = PublicHoldoutMetrics(
        n_eval_steps=2, convergence_rate=0.5, obs_flow_mae_mw=5.0, obs_vm_mae_pu=0.01, obs_zone_loss_mape_pct=10.0, obs_mismatch_cost=2.0, public_score=0.80
    )
    _r4, d4 = reg.register_candidate(grid, m_nc, source="unstable")
    assert not d4.promoted and d4.champion_version == 3

    # Reload from disk and rollback cleanly to v1.
    reg2 = ModelRegistry(reg_dir)
    champ_rec, _champ_grid = reg2.get_champion()  # type: ignore[misc]
    assert champ_rec.version == 3
    rb = reg2.rollback_to(1)
    assert rb.version == 1 and rb.is_champion
    summary = reg2.export_summary()
    assert summary["champion_version"] == 1 and summary["n_versions"] == 4


def test_cma_es_refinement_reduces_observation_mismatch() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=6, seed=42)
    problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.08, hidden_zone=grid.zones()[-1]))

    res = run_cma_es_refinement(
        problem.observed_grid,
        problem.observations,
        cal_steps=[0, 1, 2, 3],
        config=CMAESConfig(generations=6, pop_size=8, max_cal_snapshots=2, seed=42),
    )
    assert math.isfinite(res.initial_cost) and math.isfinite(res.final_cost)
    assert res.final_cost <= res.initial_cost
    assert res.cost_reduction_pct >= 0.0
    assert res.n_evaluations > 1
    assert len(res.cost_history) == 7

    m_init = evaluate_public_holdout(problem.observed_grid, problem.observations, eval_steps=[4, 5])
    m_best = evaluate_public_holdout(res.best_grid, problem.observations, eval_steps=[4, 5])
    assert m_best.convergence_rate == 1.0
    assert m_best.public_score >= m_init.public_score - 0.02


def test_map_elites_builds_diverse_feasible_archive() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=6, seed=42)
    problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.10, hidden_zone=grid.zones()[-1]))

    res = run_map_elites_search(
        problem.observed_grid,
        problem.observations,
        cal_steps=[0, 1, 2, 3],
        config=MAPElitesConfig(n_iterations=14, max_cal_snapshots=2, seed=42),
    )
    assert math.isfinite(res.final_cost)
    assert res.final_cost <= res.initial_cost + 1e-9
    assert res.n_elites >= 2
    assert res.archive_coverage > 0.0
    assert len(res.elite_grids) == res.n_elites
    assert all(math.isfinite(e.cost) for e in res.elites_summary)


def test_ppo_controller_action_masking_update_and_checkpoint(tmp_path: Path) -> None:
    ctrl = PPOController(PPOConfig(hidden_dim=32, ppo_epochs=3, seed=42))
    pre = pretrain_ppo_policy(ctrl, n_episodes=16, steps_per_episode=5, seed=42)
    assert pre["n_episodes"] == 16.0
    assert math.isfinite(pre["mean_episode_reward"])

    state = build_controller_state(
        obs_cost=12.0,
        cost_rel_gain=0.2,
        public_score=0.45,
        budget_frac=0.0,
        step_frac=0.5,
        frac_inferred_lines=0.6,
        frac_inferred_zones=0.7,
        mean_r_unc=0.22,
        max_zone_res=1.5,
        n_synth_lines=1,
        surrogate_ready=False,
        stagnation_count=1,
    )
    mask = np.ones(NUM_ACTIONS, dtype=np.float32)
    mask[int(ImprovementAction.ACTIVE_QUERY_BEST)] = 0.0
    mask[int(ImprovementAction.ADAPT_SURROGATE)] = 0.0

    for _ in range(15):
        act, lp, val, probs = ctrl.select_action(state, mask, deterministic=False)
        assert act not in (ImprovementAction.ACTIVE_QUERY_BEST, ImprovementAction.ADAPT_SURROGATE)
        assert probs[int(ImprovementAction.ACTIVE_QUERY_BEST)] == 0.0
        assert probs[int(ImprovementAction.ADAPT_SURROGATE)] == 0.0
        assert math.isfinite(lp) and math.isfinite(val)
        ctrl.record_transition(state, act, mask, lp, val, reward=0.15, done=False)

    upd = ctrl.update()
    assert upd.n_transitions == 15
    assert math.isfinite(upd.policy_loss) and math.isfinite(upd.value_loss) and math.isfinite(upd.entropy)

    ckpt = tmp_path / "ppo.pt"
    save_ppo_policy(ctrl, ckpt)
    loaded = load_ppo_policy(ckpt)
    a1, _, _, p1 = ctrl.select_action(state, mask, deterministic=True)
    a2, _, _, p2 = loaded.select_action(state, mask, deterministic=True)
    assert a1 == a2
    assert np.allclose(p1, p2, atol=1e-6)


def test_self_improvement_loop_promotes_and_improves_out_of_sample(tmp_path: Path) -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    ds = generate_timeseries_dataset(grid, n_steps=9, seed=42)
    problem = apply_mask(ds, MaskConfig(seed=42, drop_line_fraction=0.10, hidden_zone=grid.zones()[-1], active_query_budget=5.0))
    oracle = ActiveQueryOracle(ds, problem, budget=5.0, seed=42)

    cfg = SelfImprovementConfig(
        n_iterations=4,
        pretrain_ppo_episodes=16,
        train_surrogate=True,
        surrogate_samples=16,
        surrogate_epochs=10,
        link_gnn_epochs=10,
        cma_generations=3,
        cma_pop_size=6,
        map_elites_iterations=6,
        action_schedule=[
            int(ImprovementAction.PHYSICS_CALIBRATE),
            int(ImprovementAction.ACTIVE_QUERY_BEST),
            int(ImprovementAction.CMA_ES_REFINE),
            int(ImprovementAction.GNN_LINK_COMPLETE),
        ],
        seed=42,
    )
    reg_dir = tmp_path / "loop_reg"
    rep = run_self_improvement_loop(
        problem.observed_grid,
        problem.observations,
        registry_dir=reg_dir,
        oracle=oracle,
        train_steps=[0, 1, 2, 3],
        gate_val_steps=[4, 5],
        config=cfg,
    )
    assert rep.n_promotions >= 1
    assert rep.champion_public_metrics.public_score >= rep.baseline_public_metrics.public_score
    assert rep.total_budget_spent <= 5.0 + 1e-9
    assert (reg_dir / "registry.json").exists()
    assert (reg_dir / "ppo_policy.pt").exists()

    masked_gt = evaluate_candidate_grid(problem.observed_grid, ds, eval_steps=[6, 7, 8], include_stability=False)
    champ_gt = evaluate_candidate_grid(rep.champion_grid, ds, eval_steps=[6, 7, 8], include_stability=False)
    assert champ_gt.composite_score > masked_gt.composite_score


def test_cli_evolve_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reg_dir = tmp_path / "cli_reg"
    rc = cli_main(
        [
            "evolve",
            "--case",
            "ieee14",
            "--steps",
            "6",
            "--iterations",
            "2",
            "--budget",
            "3.0",
            "--registry-dir",
            str(reg_dir),
            "--no-surrogate",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["case"] == "ieee14"
    assert payload["n_promotions"] >= 0
    assert "registry" in payload
    assert payload["registry"]["n_versions"] == 3
    assert payload["external_gt_champion"]["composite_score"] >= payload["external_gt_masked"]["composite_score"] - 0.05
