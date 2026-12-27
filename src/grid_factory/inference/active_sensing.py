"""Value-of-Information (VoI) active sensing and closed-loop recalibration."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from grid_factory.core.schema import GridModel, ObservationBundle, Provenance
from grid_factory.inference.calibration import CalibrationConfig
from grid_factory.inference.ensemble import CalibratedEnsemble, build_calibrated_ensemble
from grid_factory.inference.synthesis import disaggregate_zonal_loads
from grid_factory.twin_lab.masking import ActiveQueryOracle


class QueryRecommendation(BaseModel):
    query_type: Literal["zone_load_proxies", "line_specs", "hidden_corridor", "bus_voltage_sensor"]
    target: str | int
    expected_voi: float
    cost: float
    voi_per_cost: float
    rationale: str


class ActiveRoundRecord(BaseModel):
    round_index: int
    query_executed: QueryRecommendation | None = None
    budget_spent: float = 0.0
    budget_remaining: float = 0.0
    calibration_cost: float = 0.0
    mean_loss_std_mw: float = 0.0
    mean_flow_std_mw: float = 0.0


class ActiveCalibrationResult(BaseModel):
    initial_ensemble: CalibratedEnsemble
    final_ensemble: CalibratedEnsemble
    final_grid: GridModel
    updated_observations: ObservationBundle
    rounds: list[ActiveRoundRecord] = Field(default_factory=list)
    total_budget_spent: float = 0.0


def rank_active_queries(
    ensemble: CalibratedEnsemble,
    observations: ObservationBundle,
    queried_history: set[tuple[str, str]] | None = None,
) -> list[QueryRecommendation]:
    """Rank budgeted open-data queries by estimated Value-of-Information per unit cost."""
    done = queried_history or set()
    ref_grid = ensemble.best_grid()
    bus_map = ref_grid.bus_map()
    zones = ref_grid.zones()

    # Sample up to 2 representative snapshots (median and peak load) for fast uncertainty estimation.
    if not observations.snapshots:
        return []
    ordered_snaps = sorted(observations.snapshots, key=lambda s: sum(s.zone_load_p_mw.values()))
    sample_snaps = [ordered_snaps[len(ordered_snaps) // 2]]
    if len(ordered_snaps) > 1:
        sample_snaps.append(ordered_snaps[-1])

    forecasts = [ensemble.predict_snapshot(s) for s in sample_snaps]
    obs_vm_buses = {bid for s in observations.snapshots for bid in s.observed_bus_vm_pu}

    # Aggregate epistemic uncertainties by bus, line, and zone.
    vm_std_by_bus: dict[int, float] = {}
    for b in ref_grid.buses:
        vals = [fc.bus_vm_std_pu.get(b.bus_id, 0.0) for fc in forecasts]
        vm_std_by_bus[b.bus_id] = float(np.mean(vals))

    flow_std_by_line: dict[int, float] = {}
    for ln in ref_grid.lines:
        vals = [fc.line_p_std_mw.get(ln.line_id, 0.0) for fc in forecasts]
        flow_std_by_line[ln.line_id] = float(np.mean(vals))

    loss_std_by_zone: dict[str, float] = {}
    for z in zones:
        vals = [fc.zone_loss_std_mw.get(z, 0.0) for fc in forecasts]
        loss_std_by_zone[z] = float(np.mean(vals))

    zone_res = ensemble.zone_residual_stats
    recs: list[QueryRecommendation] = []
    costs = ActiveQueryOracle.COSTS

    # 1. zone_load_proxies for zones with inferred loads.
    for z in zones:
        key = ("zone_load_proxies", z)
        if key in done:
            continue
        has_inferred_load = any(
            ld.in_service and ld.bus in bus_map and bus_map[ld.bus].zone == z and ld.provenance == Provenance.INFERRED
            for ld in ref_grid.loads
        )
        if not has_inferred_load:
            continue
        z_vm_u = float(np.mean([vm_std_by_bus[b.bus_id] for b in ref_grid.buses if b.zone == z]))
        z_flow_u = float(
            np.mean(
                [flow_std_by_line[ln.line_id] for ln in ref_grid.lines if bus_map[ln.from_bus].zone == z or bus_map[ln.to_bus].zone == z]
                or [0.0]
            )
        )
        voi = 1.6 * z_flow_u / 10.0 + 1.2 * z_vm_u / 0.01 + 1.4 * zone_res.get(z, 0.0)
        c = costs["zone_load_proxies"]
        recs.append(
            QueryRecommendation(
                query_type="zone_load_proxies",
                target=z,
                expected_voi=float(voi),
                cost=c,
                voi_per_cost=float(voi / c),
                rationale=f"Zone {z} uses inferred loads (flow_std={z_flow_u:.1f} MW, res={zone_res.get(z, 0.0):.2f}).",
            )
        )

    # 2. line_specs for uncertain/coarsened lines.
    for ln in ref_grid.lines:
        key = ("line_specs", str(ln.line_id))
        if key in done:
            continue
        if ln.provenance == Provenance.OBSERVED and ln.r_uncertainty_rel <= 0.05:
            continue
        f_u = flow_std_by_line.get(ln.line_id, 0.0)
        z_r = 0.5 * (zone_res.get(bus_map[ln.from_bus].zone, 0.0) + zone_res.get(bus_map[ln.to_bus].zone, 0.0))
        voi = 1.0 * f_u / 10.0 + 1.5 * ln.r_uncertainty_rel + 0.6 * z_r
        c = costs["line_specs"]
        recs.append(
            QueryRecommendation(
                query_type="line_specs",
                target=ln.line_id,
                expected_voi=float(voi),
                cost=c,
                voi_per_cost=float(voi / c),
                rationale=f"Line {ln.line_id} uncertain (r_unc={ln.r_uncertainty_rel:.2f}, flow_std={f_u:.1f} MW).",
            )
        )

    # 3. hidden_corridor for zones with elevated residuals and loss uncertainty.
    for z in zones:
        key = ("hidden_corridor", z)
        if key in done:
            continue
        z_loss_u = loss_std_by_zone.get(z, 0.0)
        z_r = zone_res.get(z, 0.0)
        has_inferred_ln = any(
            ln.provenance == Provenance.INFERRED
            and (bus_map[ln.from_bus].zone == z or bus_map[ln.to_bus].zone == z)
            for ln in ref_grid.lines
        )
        bonus = 1.2 if has_inferred_ln else 0.0
        voi = 1.5 * z_r + 1.0 * (z_loss_u / 5.0) + bonus
        c = costs["hidden_corridor"]
        recs.append(
            QueryRecommendation(
                query_type="hidden_corridor",
                target=z,
                expected_voi=float(voi),
                cost=c,
                voi_per_cost=float(voi / c),
                rationale=f"Zone {z} hotspot for hidden lines (loss_std={z_loss_u:.2f} MW, res={z_r:.2f}).",
            )
        )

    # 4. bus_voltage_sensor for unobserved buses with high voltage std.
    for b in ref_grid.buses:
        if b.bus_id in obs_vm_buses:
            continue
        key = ("bus_voltage_sensor", str(b.bus_id))
        if key in done:
            continue
        v_u = vm_std_by_bus.get(b.bus_id, 0.0)
        voi = 1.2 * (v_u / 0.01) + 0.4 * zone_res.get(b.zone, 0.0)
        c = costs["bus_voltage_sensor"]
        recs.append(
            QueryRecommendation(
                query_type="bus_voltage_sensor",
                target=b.bus_id,
                expected_voi=float(voi),
                cost=c,
                voi_per_cost=float(voi / c),
                rationale=f"Bus {b.bus_id} unobserved (vm_std={v_u:.4f} pu).",
            )
        )

    recs.sort(key=lambda r: r.voi_per_cost, reverse=True)
    return recs


def _ensemble_uncertainty_summary(
    ensemble: CalibratedEnsemble,
    observations: ObservationBundle,
) -> tuple[float, float]:
    if not observations.snapshots:
        return 0.0, 0.0
    snap = observations.snapshots[len(observations.snapshots) // 2]
    fc = ensemble.predict_snapshot(snap)
    mean_flow_std = float(np.mean(list(fc.line_p_std_mw.values()))) if fc.line_p_std_mw else 0.0
    return float(fc.total_loss_std_mw), mean_flow_std


def run_active_calibration_loop(
    observed_grid: GridModel,
    observations: ObservationBundle,
    oracle: ActiveQueryOracle,
    cal_steps: list[int] | None = None,
    n_rounds: int = 3,
    n_members: int = 3,
    seed: int = 42,
    config: CalibrationConfig | None = None,
) -> ActiveCalibrationResult:
    """Execute budgeted active data acquisition + ensemble recalibration loop."""
    working_grid = observed_grid.clone()
    working_obs = observations.model_copy(deep=True)
    queried_history: set[tuple[str, str]] = set()

    initial_ens = build_calibrated_ensemble(
        working_grid,
        working_obs,
        cal_steps=cal_steps,
        n_members=n_members,
        seed=seed,
        config=config,
    )
    current_ens = initial_ens
    rounds: list[ActiveRoundRecord] = []

    for r_idx in range(n_rounds):
        ranked = rank_active_queries(current_ens, working_obs, queried_history=queried_history)
        chosen: QueryRecommendation | None = None
        for rec in ranked:
            if rec.cost <= oracle.budget_remaining + 1e-9:
                chosen = rec
                break
        if chosen is None:
            break

        queried_history.add((chosen.query_type, str(chosen.target)))
        working_grid = current_ens.best_grid()

        if chosen.query_type == "zone_load_proxies":
            zone = str(chosen.target)
            shares = oracle.query_zone_load_proxies(zone)
            if shares:
                bus_map = working_grid.bus_map()
                z_lp = {z: 0.0 for z in working_grid.zones()}
                z_lq = {z: 0.0 for z in working_grid.zones()}
                for ld in working_grid.loads:
                    if ld.in_service and ld.bus in bus_map:
                        z = bus_map[ld.bus].zone
                        z_lp[z] += ld.p_mw
                        z_lq[z] += ld.q_mvar
                # Never mix normalized oracle shares with capacity priors in the queried zone:
                # set explicit 0.0 for buses absent from `shares` and preserve existing weights for other zones.
                cur_weights: dict[int, float] = {}
                existing_p: dict[int, float] = {}
                for ld in working_grid.loads:
                    if ld.in_service and ld.bus in bus_map:
                        existing_p[ld.bus] = existing_p.get(ld.bus, 0.0) + max(abs(ld.p_mw), 0.0)
                for b in working_grid.buses:
                    if b.zone == zone:
                        cur_weights[b.bus_id] = float(shares.get(b.bus_id, 0.0))
                    elif b.bus_id in existing_p:
                        cur_weights[b.bus_id] = existing_p[b.bus_id]
                working_grid = disaggregate_zonal_loads(working_grid, z_lp, z_lq, bus_weights=cur_weights)
                # Mark non-queried zones back as INFERRED so future queries still see them.
                bus_map2 = working_grid.bus_map()
                for ld in working_grid.loads:
                    if bus_map2[ld.bus].zone != zone and ("zone_load_proxies", bus_map2[ld.bus].zone) not in queried_history:
                        ld.provenance = Provenance.INFERRED

        elif chosen.query_type == "line_specs":
            lid = int(chosen.target)
            revealed = oracle.query_line_specs(lid)
            for i, ln in enumerate(working_grid.lines):
                if ln.line_id == lid:
                    working_grid.lines[i] = revealed
                    break

        elif chosen.query_type == "hidden_corridor":
            zone = str(chosen.target)
            revealed_ln = oracle.query_hidden_corridor(target_zone=zone)
            if revealed_ln is not None and all(ln.line_id != revealed_ln.line_id for ln in working_grid.lines):
                working_grid.lines.append(revealed_ln)

        elif chosen.query_type == "bus_voltage_sensor":
            bid = int(chosen.target)
            series = oracle.query_bus_voltage_sensor(bid)
            for snap in working_obs.snapshots:
                if snap.step_index in series:
                    snap.observed_bus_vm_pu[bid] = series[snap.step_index]

        round_cfg = (config or CalibrationConfig()).model_copy(update={"max_nfev": 4})
        current_ens = build_calibrated_ensemble(
            working_grid,
            working_obs,
            cal_steps=cal_steps,
            n_members=n_members,
            seed=seed + (r_idx + 1) * 17,
            config=round_cfg,
            # Queried zone shares are already applied to working_grid with Provenance.OBSERVED,
            # so calibration keeps them fixed instead of re-disaggregating from a prior dictionary.
            load_prior_weights=None,
        )
        loss_std, flow_std = _ensemble_uncertainty_summary(current_ens, working_obs)
        best_cost = min(m.calibration_cost for m in current_ens.members)
        rounds.append(
            ActiveRoundRecord(
                round_index=r_idx + 1,
                query_executed=chosen,
                budget_spent=float(oracle.budget_spent),
                budget_remaining=float(oracle.budget_remaining),
                calibration_cost=float(best_cost),
                mean_loss_std_mw=loss_std,
                mean_flow_std_mw=flow_std,
            )
        )

    return ActiveCalibrationResult(
        initial_ensemble=initial_ens,
        final_ensemble=current_ens,
        final_grid=current_ens.best_grid(),
        updated_observations=working_obs,
        rounds=rounds,
        total_budget_spent=float(oracle.budget_spent),
    )
