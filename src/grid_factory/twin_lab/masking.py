"""Partial observability masking operators and budgeted ActiveQueryOracle for Twin-Lab."""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
import numpy as np
from pydantic import BaseModel, Field

from grid_factory.core.priors import nearest_voltage_prior
from grid_factory.core.schema import (
    GridModel,
    LineSpec,
    LoadSpec,
    ObservationBundle,
    Provenance,
    SnapshotObservation,
)
from grid_factory.physics.power_flow import run_ac_power_flow
from grid_factory.physics.security import _find_true_bridges_multigraph
from grid_factory.twin_lab.benchmarks import TwinGroundTruthDataset


class MaskConfig(BaseModel):
    seed: int = 42
    drop_line_fraction: float = Field(default=0.12, ge=0.0, le=0.5)
    hide_below_kv: float | None = None
    hidden_zone: str | None = None
    coarsen_line_params: bool = True
    param_noise_sigma_log: float = Field(default=0.22, ge=0.0)
    aggregate_loads_by_zone: bool = True
    observed_vm_fraction: float = Field(default=0.35, gt=0.0, le=1.0)
    observed_flow_fraction: float = Field(default=0.30, gt=0.0, le=1.0)
    vm_noise_std_pu: float = Field(default=0.003, ge=0.0)
    flow_noise_std_mw: float = Field(default=1.5, ge=0.0)
    loss_noise_std_mw: float = Field(default=0.35, ge=0.0)
    active_query_budget: float = Field(default=10.0, ge=0.0)


class MaskedTwinProblem(BaseModel):
    case_name: str
    config: MaskConfig
    observed_grid: GridModel
    observations: ObservationBundle
    dropped_line_ids: list[int] = Field(default_factory=list)
    coarsened_line_ids: list[int] = Field(default_factory=list)
    observed_vm_buses: list[int] = Field(default_factory=list)
    observed_flow_lines: list[int] = Field(default_factory=list)
    hidden_zone: str | None = None
    masked_below_kv: float | None = None


def _is_connected_after_drop(grid: GridModel, drop_id: int) -> bool:
    mg = nx.MultiGraph()
    for b in grid.buses:
        mg.add_node(b.bus_id)
    for ln in grid.lines:
        if ln.in_service and ln.line_id != drop_id:
            mg.add_edge(ln.from_bus, ln.to_bus)
    for tr in grid.transformers:
        if tr.in_service:
            mg.add_edge(tr.hv_bus, tr.lv_bus)
    return nx.is_connected(mg) if len(mg) > 0 else True


def apply_mask(dataset: TwinGroundTruthDataset, config: MaskConfig | None = None) -> MaskedTwinProblem:
    """Apply realistic partial-observability masking while keeping observed_grid connected."""
    cfg = config or MaskConfig(seed=dataset.seed)
    rng = np.random.default_rng(cfg.seed)
    obs_grid = dataset.base_grid.clone()
    bus_map = obs_grid.bus_map()

    # 1. Identify tie lines (always prioritize observing tie lines between zones).
    tie_lines = [
        ln.line_id
        for ln in obs_grid.lines
        if ln.in_service and bus_map[ln.from_bus].zone != bus_map[ln.to_bus].zone
    ]

    # 2. Drop non-bridge lines (keeping graph connected).
    dropped_ids: list[int] = []
    bridge_keys = _find_true_bridges_multigraph(obs_grid)
    priority_candidates: list[int] = []
    other_candidates: list[int] = []
    for ln in obs_grid.lines:
        if not ln.in_service:
            continue
        if f"line:{ln.line_id}" in bridge_keys:
            continue
        if ln.line_id in tie_lines:
            continue
        if cfg.hidden_zone and (bus_map[ln.from_bus].zone == cfg.hidden_zone or bus_map[ln.to_bus].zone == cfg.hidden_zone):
            priority_candidates.append(ln.line_id)
        elif cfg.hide_below_kv is not None and bus_map[ln.from_bus].vn_kv < cfg.hide_below_kv:
            priority_candidates.append(ln.line_id)
        else:
            other_candidates.append(ln.line_id)

    n_target_drop = int(round(cfg.drop_line_fraction * len(obs_grid.lines)))
    if n_target_drop > 0 and (priority_candidates or other_candidates):
        # Preserve priority for hidden-zone / below-kV lines while shuffling deterministically within each tier.
        rng.shuffle(priority_candidates)
        rng.shuffle(other_candidates)
        candidates = priority_candidates + other_candidates
        for lid in candidates:
            if len(dropped_ids) >= n_target_drop:
                break
            if _is_connected_after_drop(obs_grid, lid):
                for ln in obs_grid.lines:
                    if ln.line_id == lid:
                        ln.in_service = False
                        break
                dropped_ids.append(lid)

    obs_grid.lines = [ln for ln in obs_grid.lines if ln.line_id not in dropped_ids]

    # 3. Coarsen line parameters to voltage-class priors with lognormal perturbation.
    coarsened_ids: list[int] = []
    if cfg.coarsen_line_params:
        for ln in obs_grid.lines:
            in_hidden_zone = cfg.hidden_zone is not None and (
                bus_map[ln.from_bus].zone == cfg.hidden_zone or bus_map[ln.to_bus].zone == cfg.hidden_zone
            )
            below_kv = cfg.hide_below_kv is not None and bus_map[ln.from_bus].vn_kv < cfg.hide_below_kv
            # Always coarsen a broad set (hidden zone/tier or all lines if neither specified).
            should_coarsen = in_hidden_zone or below_kv or (cfg.hidden_zone is None and cfg.hide_below_kv is None)
            if should_coarsen:
                vn = bus_map[ln.from_bus].vn_kv
                prior = nearest_voltage_prior(vn)
                r_mult = float(np.exp(rng.normal(0.0, cfg.param_noise_sigma_log)))
                x_mult = float(np.exp(rng.normal(0.0, cfg.param_noise_sigma_log)))
                # Guard against MATPOWER low-vn_kv lines (e.g. IEEE 14 0.208 kV) where absolute catalog ohms blow up Z_pu.
                if vn < 10.0 or abs(ln.x_ohm_per_km) < 0.05 * prior.x_ohm_per_km:
                    bias = float(rng.choice([-0.45, 0.55]))
                    if ln.r_ohm_per_km > 0:
                        ln.r_ohm_per_km = float(ln.r_ohm_per_km * math.exp(bias) * r_mult)
                    ln.x_ohm_per_km = float(abs(ln.x_ohm_per_km) * math.exp(bias) * x_mult)
                else:
                    if ln.r_ohm_per_km > 0:
                        ln.r_ohm_per_km = float(0.4 * ln.r_ohm_per_km + 0.6 * prior.r_ohm_per_km) * r_mult
                    ln.x_ohm_per_km = float(0.4 * abs(ln.x_ohm_per_km) + 0.6 * prior.x_ohm_per_km) * x_mult
                    ln.c_nf_per_km = float(prior.c_nf_per_km)
                ln.r_uncertainty_rel = max(cfg.param_noise_sigma_log, 0.15)
                ln.x_uncertainty_rel = max(cfg.param_noise_sigma_log, 0.15)
                ln.provenance = Provenance.INFERRED
                coarsened_ids.append(ln.line_id)

    # 4. Aggregate nodal loads into naive uniform zonal split on the observed grid.
    if cfg.aggregate_loads_by_zone and obs_grid.loads:
        zones = obs_grid.zones()
        zone_buses: dict[str, list[int]] = {z: [] for z in zones}
        for b in obs_grid.buses:
            if b.bus_type == "pq":
                zone_buses[b.zone].append(b.bus_id)
        for z in zones:
            if not zone_buses[z]:
                zone_buses[z] = [b.bus_id for b in obs_grid.buses if b.zone == z]

        zone_tot_p: dict[str, float] = {z: 0.0 for z in zones}
        zone_tot_q: dict[str, float] = {z: 0.0 for z in zones}
        for ld in obs_grid.loads:
            if not ld.in_service:
                continue
            z = bus_map[ld.bus].zone
            zone_tot_p[z] += ld.p_mw
            zone_tot_q[z] += ld.q_mvar

        new_loads: list[LoadSpec] = []
        lid = 0
        for z in zones:
            target_buses = zone_buses[z]
            if not target_buses or (abs(zone_tot_p[z]) < 1e-6 and abs(zone_tot_q[z]) < 1e-6):
                continue
            n_b = len(target_buses)
            for bid in target_buses:
                new_loads.append(
                    LoadSpec(
                        load_id=lid,
                        name=f"AggLoad_{z}_{bid}",
                        bus=bid,
                        p_mw=zone_tot_p[z] / n_b,
                        q_mvar=zone_tot_q[z] / n_b,
                        in_service=True,
                        provenance=Provenance.INFERRED,
                    )
                )
                lid += 1
        obs_grid.loads = new_loads

    # Ensure masked starting model is AC-feasible; damp coarsened impedances once toward base if needed.
    if coarsened_ids and not run_ac_power_flow(obs_grid).converged:
        base_line_map = {ln.line_id: ln for ln in dataset.base_grid.lines}
        coarsened_set = set(coarsened_ids)
        for ln in obs_grid.lines:
            if ln.line_id in coarsened_set and ln.line_id in base_line_map:
                bl = base_line_map[ln.line_id]
                ln.r_ohm_per_km = 0.5 * (ln.r_ohm_per_km + bl.r_ohm_per_km)
                ln.x_ohm_per_km = 0.5 * (ln.x_ohm_per_km + bl.x_ohm_per_km)

    # 5. Select observed buses & lines for public telemetry (favor tie lines + non-hidden zone).
    all_buses = [b.bus_id for b in obs_grid.buses if b.zone != cfg.hidden_zone]
    if not all_buses:
        all_buses = [b.bus_id for b in obs_grid.buses]
    n_obs_vm = max(1, int(round(cfg.observed_vm_fraction * len(obs_grid.buses))))
    obs_vm_buses = sorted(int(x) for x in rng.choice(all_buses, size=min(n_obs_vm, len(all_buses)), replace=False))

    avail_lines = [ln.line_id for ln in obs_grid.lines]
    n_obs_flow = max(1, int(round(cfg.observed_flow_fraction * len(dataset.base_grid.lines))))
    chosen_flows = list(tie_lines)
    rem_lines = [lid for lid in avail_lines if lid not in chosen_flows]
    rng.shuffle(rem_lines)
    for lid in rem_lines:
        if len(chosen_flows) >= n_obs_flow:
            break
        chosen_flows.append(lid)
    obs_flow_lines = sorted(chosen_flows[: max(len(chosen_flows), 1)])

    # 6. Build noisy ObservationBundle across all snapshots.
    snap_obs: list[SnapshotObservation] = []
    for snap in dataset.snapshots:
        vm_obs = {
            bid: float(snap.pf_result.bus_vm_pu[bid] + rng.normal(0.0, cfg.vm_noise_std_pu))
            for bid in obs_vm_buses
            if bid in snap.pf_result.bus_vm_pu
        }
        p_obs = {
            lid: float(snap.pf_result.line_p_from_mw[lid] + rng.normal(0.0, cfg.flow_noise_std_mw))
            for lid in obs_flow_lines
            if lid in snap.pf_result.line_p_from_mw
        }
        q_obs = {
            lid: float(snap.pf_result.line_q_from_mvar[lid] + rng.normal(0.0, cfg.flow_noise_std_mw))
            for lid in obs_flow_lines
            if lid in snap.pf_result.line_q_from_mvar
        }
        rep_loss = {
            z: max(0.0, float(val + rng.normal(0.0, cfg.loss_noise_std_mw)))
            for z, val in snap.zone_total_loss_mw.items()
        }
        snap_obs.append(
            SnapshotObservation(
                step_index=snap.step_index,
                timestamp_label=snap.timestamp_label,
                ambient_temp_c=snap.ambient_temp_c,
                wind_speed_ms=snap.wind_speed_ms,
                solar_irradiance_wm2=snap.solar_irradiance_wm2,
                zone_load_p_mw=dict(snap.zone_load_p_mw),
                zone_load_q_mvar=dict(snap.zone_load_q_mvar),
                zone_gen_p_mw=dict(snap.zone_gen_p_mw),
                observed_bus_vm_pu=vm_obs,
                observed_line_p_from_mw=p_obs,
                observed_line_q_from_mvar=q_obs,
                zone_reported_loss_mw=rep_loss,
                outaged_lines=[lid for lid in snap.outaged_lines if lid not in dropped_ids],
            )
        )

    return MaskedTwinProblem(
        case_name=dataset.case_name,
        config=cfg,
        observed_grid=obs_grid,
        observations=ObservationBundle(
            grid_name=dataset.case_name,
            snapshots=snap_obs,
            metadata={"dropped_lines": dropped_ids, "coarsened_lines": coarsened_ids},
        ),
        dropped_line_ids=dropped_ids,
        coarsened_line_ids=coarsened_ids,
        observed_vm_buses=obs_vm_buses,
        observed_flow_lines=obs_flow_lines,
        hidden_zone=cfg.hidden_zone,
        masked_below_kv=cfg.hide_below_kv,
    )


class ActiveQueryOracle:
    """Budgeted open-data query simulator revealing noisy ground-truth details."""

    COSTS: dict[str, float] = {
        "zone_load_proxies": 1.5,
        "line_specs": 1.0,
        "hidden_corridor": 2.5,
        "bus_voltage_sensor": 1.0,
    }

    def __init__(
        self,
        dataset: TwinGroundTruthDataset,
        problem: MaskedTwinProblem,
        budget: float | None = None,
        seed: int = 123,
    ) -> None:
        self.dataset = dataset
        self.problem = problem
        self.budget_total = float(problem.config.active_query_budget if budget is None else budget)
        self.budget_spent = 0.0
        self.rng = np.random.default_rng(seed)
        self.history: list[dict[str, Any]] = []
        self._base_lines = {ln.line_id: ln for ln in dataset.base_grid.lines}
        self._remaining_dropped = list(problem.dropped_line_ids)

    @property
    def budget_remaining(self) -> float:
        return max(0.0, self.budget_total - self.budget_spent)

    def _charge(self, query_type: str) -> float:
        cost = self.COSTS[query_type]
        if self.budget_spent + cost > self.budget_total + 1e-9:
            raise ValueError(f"Insufficient query budget: need {cost}, remaining {self.budget_remaining:.2f}")
        self.budget_spent += cost
        return cost

    def query_zone_load_proxies(self, zone: str) -> dict[int, float]:
        """Return noisy nodal load share weights inside `zone`."""
        cost = self._charge("zone_load_proxies")
        bus_map = self.dataset.base_grid.bus_map()
        shares: dict[int, float] = {}
        for ld in self.dataset.base_grid.loads:
            if ld.in_service and bus_map[ld.bus].zone == zone:
                noisy = max(0.0, ld.p_mw * float(np.exp(self.rng.normal(0.0, 0.06))))
                shares[ld.bus] = shares.get(ld.bus, 0.0) + noisy
        tot = sum(shares.values())
        norm_shares = {b: (v / tot if tot > 0 else 0.0) for b, v in shares.items()}
        self.history.append({"query": "zone_load_proxies", "zone": zone, "cost": cost})
        return norm_shares

    def query_line_specs(self, line_id: int) -> LineSpec:
        """Reveal near-true electrical parameters for a known corridor."""
        if line_id not in self._base_lines:
            raise KeyError(f"Unknown line_id: {line_id}")
        cost = self._charge("line_specs")
        ln = self._base_lines[line_id].model_copy(deep=True)
        ln.r_ohm_per_km *= float(np.exp(self.rng.normal(0.0, 0.03)))
        ln.x_ohm_per_km *= float(np.exp(self.rng.normal(0.0, 0.03)))
        ln.r_uncertainty_rel = 0.03
        ln.x_uncertainty_rel = 0.03
        ln.provenance = Provenance.OBSERVED
        self.history.append({"query": "line_specs", "line_id": line_id, "cost": cost})
        return ln

    def query_hidden_corridor(self, target_zone: str | None = None) -> LineSpec | None:
        """Reveal one previously dropped hidden line (optionally prioritized by zone)."""
        cost = self._charge("hidden_corridor")
        if not self._remaining_dropped:
            self.history.append({"query": "hidden_corridor", "line_id": None, "cost": cost})
            return None
        bus_map = self.dataset.base_grid.bus_map()
        chosen_id = self._remaining_dropped[0]
        if target_zone is not None:
            for lid in self._remaining_dropped:
                ln = self._base_lines[lid]
                if bus_map[ln.from_bus].zone == target_zone or bus_map[ln.to_bus].zone == target_zone:
                    chosen_id = lid
                    break
        self._remaining_dropped.remove(chosen_id)
        ln = self._base_lines[chosen_id].model_copy(deep=True)
        ln.r_uncertainty_rel = 0.05
        ln.x_uncertainty_rel = 0.05
        ln.provenance = Provenance.OBSERVED
        self.history.append({"query": "hidden_corridor", "line_id": chosen_id, "cost": cost})
        return ln

    def query_bus_voltage_sensor(self, bus_id: int) -> dict[int, float]:
        """Reveal noisy voltage time series at a previously unobserved bus."""
        cost = self._charge("bus_voltage_sensor")
        series: dict[int, float] = {}
        for snap in self.dataset.snapshots:
            if bus_id in snap.pf_result.bus_vm_pu:
                series[snap.step_index] = float(snap.pf_result.bus_vm_pu[bus_id] + self.rng.normal(0.0, 0.002))
        self.history.append({"query": "bus_voltage_sensor", "bus_id": bus_id, "cost": cost})
        return series
