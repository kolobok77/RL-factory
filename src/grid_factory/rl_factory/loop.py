"""Closed-loop RL-Factory self-improvement orchestrator (strictly zero GT leakage)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from grid_factory.core.schema import GridModel, ObservationBundle, Provenance
from grid_factory.inference.active_sensing import rank_active_queries
from grid_factory.inference.calibration import CalibrationConfig, calibrate_grid
from grid_factory.inference.ensemble import build_calibrated_ensemble
from grid_factory.inference.synthesis import disaggregate_zonal_loads
from grid_factory.rl_factory.evolution import (
    CMAESConfig,
    MAPElitesConfig,
    run_cma_es_refinement,
    run_map_elites_search,
)
from grid_factory.rl_factory.ppo_controller import (
    NUM_ACTIONS,
    ImprovementAction,
    PPOConfig,
    PPOController,
    PPOUpdateMetrics,
    build_controller_state,
    pretrain_ppo_policy,
    save_ppo_policy,
)
from grid_factory.rl_factory.registry import (
    ModelRegistry,
    PromotionGateConfig,
    PublicHoldoutMetrics,
    evaluate_public_holdout,
)
from grid_factory.surrogate.graph_data import generate_surrogate_dataset
from grid_factory.surrogate.link_completion import (
    CandidateLinkPrediction,
    LinkCompletionConfig,
    complete_hidden_topology,
    train_link_predictor,
)
from grid_factory.surrogate.pi_gnn import (
    PIGNNConfig,
    PhysicsInformedGridGNN,
    adapt_surrogate_to_observations,
    save_pi_gnn,
    train_pi_gnn_surrogate,
)
from grid_factory.twin_lab.masking import ActiveQueryOracle


class SelfImprovementConfig(BaseModel):
    n_iterations: int = Field(default=4, ge=1)
    pretrain_ppo_episodes: int = Field(default=30, ge=0)
    train_surrogate: bool = True
    surrogate_samples: int = Field(default=24, ge=8)
    surrogate_epochs: int = Field(default=18, ge=5)
    link_gnn_epochs: int = Field(default=18, ge=5)
    cma_generations: int = Field(default=5, ge=2)
    cma_pop_size: int = Field(default=8, ge=4)
    map_elites_iterations: int = Field(default=10, ge=3)
    calibration_max_nfev: int = Field(default=6, ge=2)
    deterministic_policy: bool = False
    action_schedule: list[int] | None = None
    gate_config: PromotionGateConfig = Field(default_factory=PromotionGateConfig)
    seed: int = 42


class IterationRecord(BaseModel):
    iteration: int
    action: str
    action_id: int
    action_probs: list[float] = Field(default_factory=list)
    candidate_version: int
    promoted: bool
    promotion_reason: str
    public_score: float
    obs_mismatch_cost: float
    reward: float
    budget_spent: float
    elapsed_s: float
    details: dict[str, Any] = Field(default_factory=dict)


class SelfImprovementReport(BaseModel):
    registry_dir: str
    train_steps: list[int]
    gate_val_steps: list[int]
    baseline_version: int
    champion_version: int
    baseline_public_metrics: PublicHoldoutMetrics
    champion_public_metrics: PublicHoldoutMetrics
    n_iterations: int
    n_promotions: int
    n_rejections: int
    total_budget_spent: float
    iterations: list[IterationRecord] = Field(default_factory=list)
    ppo_pretrain_stats: dict[str, float] = Field(default_factory=dict)
    ppo_online_update: PPOUpdateMetrics | None = None
    champion_grid: GridModel
    updated_observations: ObservationBundle


def _default_walk_forward_split(observations: ObservationBundle) -> tuple[list[int], list[int]]:
    steps = sorted(s.step_index for s in observations.snapshots)
    if len(steps) <= 2:
        return steps, steps
    n_train = max(2, min(len(steps) - 1, int(round(0.7 * len(steps)))))
    return steps[:n_train], steps[n_train:]


def _grid_uncertainty_stats(grid: GridModel) -> tuple[float, float, float, int]:
    in_lines = [ln for ln in grid.lines if ln.in_service]
    frac_inf_lines = (
        sum(1 for ln in in_lines if ln.provenance in (Provenance.INFERRED, Provenance.SYNTHETIC, Provenance.EQUIVALENT))
        / max(len(in_lines), 1)
    )
    mean_r_unc = float(np.mean([ln.r_uncertainty_rel for ln in in_lines])) if in_lines else 0.0
    n_synth = sum(1 for ln in in_lines if ln.provenance == Provenance.SYNTHETIC)

    bus_map = grid.bus_map()
    zones = grid.zones()
    n_inf_zones = sum(
        1
        for z in zones
        if any(ld.in_service and ld.bus in bus_map and bus_map[ld.bus].zone == z and ld.provenance == Provenance.INFERRED for ld in grid.loads)
    )
    frac_inf_zones = n_inf_zones / max(len(zones), 1)
    return float(frac_inf_lines), float(frac_inf_zones), mean_r_unc, n_synth


def run_self_improvement_loop(
    observed_grid: GridModel,
    observations: ObservationBundle,
    registry_dir: str | Path,
    oracle: ActiveQueryOracle | None = None,
    train_steps: list[int] | None = None,
    gate_val_steps: list[int] | None = None,
    pretrain_link_grids: list[GridModel] | None = None,
    config: SelfImprovementConfig | None = None,
) -> SelfImprovementReport:
    """Execute closed-loop RL-Factory self-improvement strictly without ground-truth access."""
    cfg = config or SelfImprovementConfig()
    reg_path = Path(registry_dir)
    registry = ModelRegistry(reg_path)

    if train_steps is None or gate_val_steps is None:
        auto_tr, auto_val = _default_walk_forward_split(observations)
        tr_steps = auto_tr if train_steps is None else list(train_steps)
        val_steps = auto_val if gate_val_steps is None else list(gate_val_steps)
    else:
        tr_steps = list(train_steps)
        val_steps = list(gate_val_steps)

    working_obs = observations.model_copy(deep=True)
    # Step 0: register initial baseline model.
    base_metrics = evaluate_public_holdout(observed_grid, working_obs, eval_steps=val_steps)
    base_rec, _ = registry.register_candidate(
        observed_grid,
        base_metrics,
        source="baseline",
        gate_config=cfg.gate_config,
    )
    champ_rec = base_rec
    champ_grid = observed_grid.clone()
    champ_metrics = base_metrics
    init_cost = max(base_metrics.obs_mismatch_cost, 1e-6)

    # Pretrain multi-topology HiddenLinkGNN strictly self-supervised.
    link_cfg = LinkCompletionConfig(
        hidden_dim=32,
        num_layers=3,
        epochs=cfg.link_gnn_epochs,
        n_mask_trials_per_grid=6,
        top_k_candidates=8,
        max_accept=2,
        min_prob_threshold=0.25,
        seed=cfg.seed,
    )
    link_train_pool = list(pretrain_link_grids or []) + [observed_grid.clone()]
    link_model = train_link_predictor(link_train_pool, config=link_cfg)
    cached_link_preds: list[CandidateLinkPrediction] | None = None

    # Initialize & optionally pretrain PPO meta-controller.
    controller = PPOController(PPOConfig(seed=cfg.seed))
    pretrain_stats: dict[str, float] = {}
    if cfg.pretrain_ppo_episodes > 0:
        pretrain_stats = pretrain_ppo_policy(controller, n_episodes=cfg.pretrain_ppo_episodes, seed=cfg.seed)

    surrogate_model: PhysicsInformedGridGNN | None = None
    surrogate_cfg = PIGNNConfig(hidden_dim=48, num_layers=3, epochs=cfg.surrogate_epochs, seed=cfg.seed)
    queried_history: set[tuple[str, str]] = set()
    budget_total = oracle.budget_total if oracle is not None else 0.0
    min_query_cost = min(ActiveQueryOracle.COSTS.values()) if oracle is not None else 1e9

    stagnation = 0
    last_failed_action: int | None = None
    n_promotions = 0
    n_rejections = 0
    iterations: list[IterationRecord] = []

    for t in range(cfg.n_iterations):
        t0 = time.perf_counter()
        frac_inf_lines, frac_inf_zones, mean_r_unc, n_synth = _grid_uncertainty_stats(champ_grid)
        max_z_res = max(champ_metrics.zone_residual_stats.values(), default=0.0)
        budget_rem = oracle.budget_remaining if oracle is not None else 0.0
        budget_frac = (budget_rem / budget_total) if budget_total > 0.0 else 0.0
        cost_rel_gain = (init_cost - champ_metrics.obs_mismatch_cost) / init_cost

        state = build_controller_state(
            obs_cost=champ_metrics.obs_mismatch_cost,
            cost_rel_gain=cost_rel_gain,
            public_score=champ_metrics.public_score,
            budget_frac=budget_frac,
            step_frac=t / max(cfg.n_iterations, 1),
            frac_inferred_lines=frac_inf_lines,
            frac_inferred_zones=frac_inf_zones,
            mean_r_unc=mean_r_unc,
            max_zone_res=max_z_res,
            n_synth_lines=n_synth,
            surrogate_ready=surrogate_model is not None,
            stagnation_count=stagnation,
        )

        mask = np.ones(NUM_ACTIONS, dtype=np.float32)
        if oracle is None or budget_rem + 1e-9 < min_query_cost:
            mask[int(ImprovementAction.ACTIVE_QUERY_BEST)] = 0.0
        if not cfg.train_surrogate:
            mask[int(ImprovementAction.ADAPT_SURROGATE)] = 0.0
        if last_failed_action is not None and mask.sum() > 1.0:
            alt_mask = mask.copy()
            alt_mask[last_failed_action] = 0.0
            if alt_mask.sum() >= 1.0:
                mask = alt_mask

        if cfg.action_schedule is not None and t < len(cfg.action_schedule):
            act = ImprovementAction(int(cfg.action_schedule[t]))
            log_prob = 0.0
            val = 0.0
            act_probs = [1.0 if i == int(act) else 0.0 for i in range(NUM_ACTIONS)]
        else:
            act, log_prob, val, act_probs = controller.select_action(
                state,
                mask,
                deterministic=cfg.deterministic_policy,
            )

        cand_grid = champ_grid.clone()
        obs_override: ObservationBundle | None = None
        baseline_override: PublicHoldoutMetrics | None = None
        ckpt_to_save: Path | None = None
        details: dict[str, Any] = {}
        budget_before = oracle.budget_spent if oracle is not None else 0.0

        if act == ImprovementAction.PHYSICS_CALIBRATE:
            cal = calibrate_grid(
                champ_grid,
                working_obs,
                cal_steps=tr_steps,
                config=CalibrationConfig(max_cal_snapshots=2, max_nfev=cfg.calibration_max_nfev),
                seed=cfg.seed + t * 11,
            )
            cand_grid = cal.calibrated_grid
            details = {"init_cal_cost": round(cal.initial_cost, 4), "final_cal_cost": round(cal.final_cost, 4), "n_fev": cal.n_fev}

        elif act == ImprovementAction.CMA_ES_REFINE:
            cma = run_cma_es_refinement(
                champ_grid,
                working_obs,
                cal_steps=tr_steps,
                config=CMAESConfig(
                    generations=cfg.cma_generations,
                    pop_size=cfg.cma_pop_size,
                    max_cal_snapshots=2,
                    seed=cfg.seed + t * 13,
                ),
            )
            cand_grid = cma.best_grid
            details = {"cma_init_cost": round(cma.initial_cost, 4), "cma_final_cost": round(cma.final_cost, 4), "n_evals": cma.n_evaluations}

        elif act == ImprovementAction.MAP_ELITES_EXPLORE:
            me = run_map_elites_search(
                champ_grid,
                working_obs,
                cal_steps=tr_steps,
                candidate_links=cached_link_preds,
                config=MAPElitesConfig(
                    n_iterations=cfg.map_elites_iterations,
                    max_cal_snapshots=2,
                    seed=cfg.seed + t * 17,
                ),
            )
            cand_grid = me.best_grid
            details = {"coverage": round(me.archive_coverage, 3), "n_elites": me.n_elites, "n_evals": me.n_evaluations}

        elif act == ImprovementAction.GNN_LINK_COMPLETE:
            comp = complete_hidden_topology(
                champ_grid,
                working_obs,
                link_model,
                cal_steps=tr_steps,
                zone_residual_stats=champ_metrics.zone_residual_stats,
                config=link_cfg,
            )
            cached_link_preds = comp.top_predictions
            cand_grid = comp.completed_grid
            if comp.accepted_lines:
                cal = calibrate_grid(
                    cand_grid,
                    working_obs,
                    cal_steps=tr_steps,
                    config=CalibrationConfig(max_cal_snapshots=2, max_nfev=3),
                    seed=cfg.seed + t * 19,
                )
                cand_grid = cal.calibrated_grid
            details = {
                "accepted_links": len(comp.accepted_lines),
                "link_init_cost": round(comp.initial_obs_cost, 4),
                "link_final_cost": round(comp.final_obs_cost, 4),
            }

        elif act == ImprovementAction.ACTIVE_QUERY_BEST and oracle is not None:
            ens = build_calibrated_ensemble(
                champ_grid,
                working_obs,
                cal_steps=tr_steps,
                n_members=2,
                seed=cfg.seed + t * 23,
                config=CalibrationConfig(max_cal_snapshots=2, max_nfev=3),
            )
            ranked = rank_active_queries(ens, working_obs, queried_history=queried_history)
            chosen = next((r for r in ranked if r.cost <= oracle.budget_remaining + 1e-9), None)
            if chosen is not None:
                queried_history.add((chosen.query_type, str(chosen.target)))
                cand_obs = working_obs.model_copy(deep=True)
                cand_grid = champ_grid.clone()
                if chosen.query_type == "zone_load_proxies":
                    zone = str(chosen.target)
                    shares = oracle.query_zone_load_proxies(zone)
                    if shares:
                        bus_map = cand_grid.bus_map()
                        z_lp = {z: 0.0 for z in cand_grid.zones()}
                        z_lq = {z: 0.0 for z in cand_grid.zones()}
                        existing_p: dict[int, float] = {}
                        for ld in cand_grid.loads:
                            if ld.in_service and ld.bus in bus_map:
                                z = bus_map[ld.bus].zone
                                z_lp[z] += ld.p_mw
                                z_lq[z] += ld.q_mvar
                                existing_p[ld.bus] = existing_p.get(ld.bus, 0.0) + max(abs(ld.p_mw), 0.0)
                        cur_w: dict[int, float] = {}
                        for b in cand_grid.buses:
                            if b.zone == zone:
                                cur_w[b.bus_id] = float(shares.get(b.bus_id, 0.0))
                            elif b.bus_id in existing_p:
                                cur_w[b.bus_id] = existing_p[b.bus_id]
                        cand_grid = disaggregate_zonal_loads(cand_grid, z_lp, z_lq, bus_weights=cur_w)
                        bm2 = cand_grid.bus_map()
                        for ld in cand_grid.loads:
                            if bm2[ld.bus].zone != zone and ("zone_load_proxies", bm2[ld.bus].zone) not in queried_history:
                                ld.provenance = Provenance.INFERRED
                elif chosen.query_type == "line_specs":
                    lid = int(chosen.target)
                    revealed = oracle.query_line_specs(lid)
                    for i, ln in enumerate(cand_grid.lines):
                        if ln.line_id == lid:
                            cand_grid.lines[i] = revealed
                            break
                elif chosen.query_type == "hidden_corridor":
                    revealed_ln = oracle.query_hidden_corridor(target_zone=str(chosen.target))
                    if revealed_ln is not None and all(ln.line_id != revealed_ln.line_id for ln in cand_grid.lines):
                        cand_grid.lines.append(revealed_ln)
                elif chosen.query_type == "bus_voltage_sensor":
                    bid = int(chosen.target)
                    series = oracle.query_bus_voltage_sensor(bid)
                    for snap in cand_obs.snapshots:
                        if snap.step_index in series:
                            snap.observed_bus_vm_pu[bid] = series[snap.step_index]

                cal = calibrate_grid(
                    cand_grid,
                    cand_obs,
                    cal_steps=tr_steps,
                    config=CalibrationConfig(max_cal_snapshots=2, max_nfev=4),
                    seed=cfg.seed + t * 29,
                )
                cand_grid = cal.calibrated_grid
                obs_override = cand_obs
                # Apples-to-apples gate baseline when observations expanded with new sensors.
                baseline_override = evaluate_public_holdout(champ_grid, cand_obs, eval_steps=val_steps)
                details = {"query_type": chosen.query_type, "target": str(chosen.target), "cost": chosen.cost}
            else:
                details = {"query_type": "none"}

        elif act == ImprovementAction.ADAPT_SURROGATE:
            if surrogate_model is None:
                samples = generate_surrogate_dataset(
                    champ_grid,
                    n_samples=cfg.surrogate_samples,
                    include_n1_outages=True,
                    weather_variation=True,
                    seed=cfg.seed + t * 31,
                )
                surrogate_model, train_rep = train_pi_gnn_surrogate(samples, config=surrogate_cfg, val_fraction=0.2)
                details["surrogate_val_vm_mae"] = round(train_rep.val_vm_mae_pu, 4)
            adapt_stats = adapt_surrogate_to_observations(
                surrogate_model,
                champ_grid,
                working_obs,
                cal_steps=tr_steps,
                epochs=12,
                lr=1.5e-3,
            )
            tmp_ckpt = reg_path / "_latest_surrogate.pt"
            save_pi_gnn(surrogate_model, surrogate_cfg, tmp_ckpt)
            ckpt_to_save = tmp_ckpt
            cal = calibrate_grid(
                champ_grid,
                working_obs,
                cal_steps=tr_steps,
                config=CalibrationConfig(max_cal_snapshots=2, max_nfev=3),
                seed=cfg.seed + t * 37,
            )
            cand_grid = cal.calibrated_grid
            details.update({k: round(v, 4) for k, v in adapt_stats.items()})

        eval_obs = obs_override if obs_override is not None else working_obs
        cand_metrics = evaluate_public_holdout(cand_grid, eval_obs, eval_steps=val_steps)
        rec, decision = registry.register_candidate(
            cand_grid,
            cand_metrics,
            source=act.name.lower(),
            parent_version=champ_rec.version,
            surrogate_ckpt_path=ckpt_to_save,
            metadata={"iteration": t + 1, **details},
            gate_config=cfg.gate_config,
            baseline_metrics_override=baseline_override,
        )

        # Keep newly acquired sensor data in working_obs even if recalibration didn't beat gate.
        if obs_override is not None:
            working_obs = obs_override

        if decision.promoted:
            champ_rec = rec
            champ_grid = cand_grid.clone()
            champ_metrics = cand_metrics
            stagnation = 0
            last_failed_action = None
            n_promotions += 1
        else:
            stagnation = min(stagnation + 1, 4)
            last_failed_action = int(act)
            n_rejections += 1
            if obs_override is not None and baseline_override is not None:
                champ_metrics = baseline_override

        step_cost = (oracle.budget_spent - budget_before) if oracle is not None else 0.0
        reward = float(2.0 * decision.score_delta + (0.10 if decision.promoted else 0.0) - 0.02 * step_cost - 0.01)
        if cfg.action_schedule is None:
            controller.record_transition(
                state,
                act,
                mask,
                log_prob,
                val,
                reward,
                done=(t == cfg.n_iterations - 1),
            )

        elapsed = time.perf_counter() - t0
        iterations.append(
            IterationRecord(
                iteration=t + 1,
                action=act.name,
                action_id=int(act),
                action_probs=[round(p, 3) for p in act_probs],
                candidate_version=rec.version,
                promoted=decision.promoted,
                promotion_reason=decision.reason,
                public_score=cand_metrics.public_score,
                obs_mismatch_cost=cand_metrics.obs_mismatch_cost,
                reward=reward,
                budget_spent=float(oracle.budget_spent if oracle is not None else 0.0),
                elapsed_s=float(elapsed),
                details=details,
            )
        )

    online_upd = controller.update() if cfg.action_schedule is None else None
    save_ppo_policy(controller, reg_path / "ppo_policy.pt")

    return SelfImprovementReport(
        registry_dir=str(reg_path),
        train_steps=tr_steps,
        gate_val_steps=val_steps,
        baseline_version=base_rec.version,
        champion_version=champ_rec.version,
        baseline_public_metrics=base_metrics,
        champion_public_metrics=champ_metrics,
        n_iterations=cfg.n_iterations,
        n_promotions=n_promotions,
        n_rejections=n_rejections,
        total_budget_spent=float(oracle.budget_spent if oracle is not None else 0.0),
        iterations=iterations,
        ppo_pretrain_stats=pretrain_stats,
        ppo_online_update=online_upd,
        champion_grid=champ_grid,
        updated_observations=working_obs,
    )
