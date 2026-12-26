"""Uncertainty-quantified ensemble of calibrated grid hypotheses (Randomized MAP)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from grid_factory.core.schema import GridModel, ObservationBundle, SnapshotObservation
from grid_factory.inference.calibration import CalibrationConfig, calibrate_grid
from grid_factory.physics.power_flow import run_ac_power_flow
from grid_factory.physics.security import run_n1_analysis
from grid_factory.twin_lab.benchmarks import TwinGroundTruthDataset
from grid_factory.twin_lab.evaluator import _scale_grid_to_zone_totals


class EnsembleMember(BaseModel):
    member_id: int
    seed: int
    calibration_cost: float
    weight: float
    grid: GridModel


class EnsembleSnapshotForecast(BaseModel):
    step_index: int
    bus_vm_mean_pu: dict[int, float] = Field(default_factory=dict)
    bus_vm_std_pu: dict[int, float] = Field(default_factory=dict)
    line_p_mean_mw: dict[int, float] = Field(default_factory=dict)
    line_p_std_mw: dict[int, float] = Field(default_factory=dict)
    total_loss_mean_mw: float = 0.0
    total_loss_std_mw: float = 0.0
    total_loss_ci90: tuple[float, float] = (0.0, 0.0)
    zone_loss_mean_mw: dict[str, float] = Field(default_factory=dict)
    zone_loss_std_mw: dict[str, float] = Field(default_factory=dict)


class EnsembleCoverageReport(BaseModel):
    n_eval_steps: int
    flow_ci90_coverage: float = 0.0
    voltage_ci90_coverage: float = 0.0
    total_loss_ci90_coverage: float = 0.0
    mean_flow_mae_mw: float = 0.0
    mean_loss_mape_pct: float = 0.0


def _weighted_mean_std(values: np.ndarray, weights: np.ndarray, floor: float = 0.0) -> tuple[float, float]:
    w = weights / max(float(np.sum(weights)), 1e-12)
    mean = float(np.sum(w * values))
    var = float(np.sum(w * (values - mean) ** 2))
    # Finite-sample spread factor avoids over-confident zero-variance intervals with small M.
    n = len(values)
    correction = math.sqrt(n / max(n - 1, 1)) if n > 1 else 1.0
    std = max(math.sqrt(max(var, 0.0)) * correction, floor)
    return mean, std


class CalibratedEnsemble(BaseModel):
    members: list[EnsembleMember] = Field(default_factory=list)
    cal_steps: list[int] = Field(default_factory=list)
    zone_residual_stats: dict[str, float] = Field(default_factory=dict)
    cal_flow_rmse_mw: float = 0.0
    cal_vm_rmse_pu: float = 0.0
    cal_loss_rmse_mw: float = 0.0

    def best_grid(self) -> GridModel:
        """Return a clone of the lowest-cost / highest-weight ensemble member."""
        if not self.members:
            raise ValueError("Ensemble has no members")
        best = min(self.members, key=lambda m: m.calibration_cost)
        return best.grid.clone()

    def predict_snapshot(self, obs: SnapshotObservation) -> EnsembleSnapshotForecast:
        """Propagate ensemble members through AC PF for `obs` to quantify epistemic + residual spread."""
        if not self.members:
            return EnsembleSnapshotForecast(step_index=obs.step_index)

        weights: list[float] = []
        bus_vms: dict[int, list[float]] = {}
        line_ps: dict[int, list[float]] = {}
        tot_losses: list[float] = []
        zone_losses: dict[str, list[float]] = {}
        out_set = set(obs.outaged_lines)

        for member in self.members:
            g_step = _scale_grid_to_zone_totals(
                member.grid,
                obs.zone_load_p_mw,
                obs.zone_load_q_mvar,
                obs.zone_gen_p_mw,
            )
            for ln in g_step.lines:
                if ln.line_id in out_set:
                    ln.in_service = False
            pf = run_ac_power_flow(
                g_step,
                ambient_temp_c=obs.ambient_temp_c,
                wind_speed_ms=obs.wind_speed_ms,
            )
            if not pf.converged:
                continue
            weights.append(member.weight)
            tot_losses.append(pf.total_loss_p_mw)
            for bid, vm in pf.bus_vm_pu.items():
                bus_vms.setdefault(bid, []).append(vm)
            for lid, p_mw in pf.line_p_from_mw.items():
                line_ps.setdefault(lid, []).append(p_mw)
            for z, zl in pf.zone_loss_p_mw.items():
                zone_losses.setdefault(z, []).append(zl)

        if not weights:
            return EnsembleSnapshotForecast(step_index=obs.step_index)

        w_arr = np.asarray(weights, dtype=float)
        vm_mean: dict[int, float] = {}
        vm_std: dict[int, float] = {}
        for bid, vals in bus_vms.items():
            m, s_ep = _weighted_mean_std(np.asarray(vals), w_arr[: len(vals)], floor=0.002)
            vm_mean[bid] = m
            vm_std[bid] = math.sqrt(s_ep * s_ep + self.cal_vm_rmse_pu * self.cal_vm_rmse_pu)

        p_mean: dict[int, float] = {}
        p_std: dict[int, float] = {}
        for lid, vals in line_ps.items():
            m, s_ep = _weighted_mean_std(np.asarray(vals), w_arr[: len(vals)], floor=1.5)
            p_mean[lid] = m
            p_std[lid] = math.sqrt(s_ep * s_ep + self.cal_flow_rmse_mw * self.cal_flow_rmse_mw)

        tl_mean, tl_ep = _weighted_mean_std(np.asarray(tot_losses), w_arr, floor=0.5)
        tl_std = math.sqrt(tl_ep * tl_ep + self.cal_loss_rmse_mw * self.cal_loss_rmse_mw)
        ci_half = 1.645 * tl_std
        z_loss_res = self.cal_loss_rmse_mw / max(math.sqrt(len(zone_losses)), 1.0)
        z_mean: dict[str, float] = {}
        z_std: dict[str, float] = {}
        for z, vals in zone_losses.items():
            m, s_ep = _weighted_mean_std(np.asarray(vals), w_arr[: len(vals)], floor=0.3)
            z_mean[z] = m
            z_std[z] = math.sqrt(s_ep * s_ep + z_loss_res * z_loss_res)

        return EnsembleSnapshotForecast(
            step_index=obs.step_index,
            bus_vm_mean_pu=vm_mean,
            bus_vm_std_pu=vm_std,
            line_p_mean_mw=p_mean,
            line_p_std_mw=p_std,
            total_loss_mean_mw=tl_mean,
            total_loss_std_mw=tl_std,
            total_loss_ci90=(max(0.0, tl_mean - ci_half), tl_mean + ci_half),
            zone_loss_mean_mw=z_mean,
            zone_loss_std_mw=z_std,
        )

    def predict_n1_risk_probabilities(self, top_k_ac: int | None = 15) -> dict[str, float]:
        """Fraction of ensemble members flagging each branch as N-1 critical."""
        if not self.members:
            return {}
        counts: dict[str, float] = {}
        total_w = 0.0
        for m in self.members:
            rep = run_n1_analysis(m.grid, top_k_ac=top_k_ac)
            if not rep.base_converged:
                continue
            total_w += m.weight
            for br in rep.critical_branches:
                counts[br] = counts.get(br, 0.0) + m.weight
        if total_w <= 1e-12:
            return {}
        return {br: float(val / total_w) for br, val in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)}

    def evaluate_coverage(
        self,
        ground_truth: TwinGroundTruthDataset,
        eval_steps: list[int] | None = None,
    ) -> EnsembleCoverageReport:
        """Compute empirical 90% interval coverage and ensemble-mean error on held-out snapshots."""
        snaps = (
            [s for s in ground_truth.snapshots if s.step_index in set(eval_steps)]
            if eval_steps is not None
            else list(ground_truth.snapshots)
        )
        if not snaps:
            return EnsembleCoverageReport(n_eval_steps=0)

        flow_hits = 0
        flow_tot = 0
        vm_hits = 0
        vm_tot = 0
        loss_hits = 0
        flow_errs: list[float] = []
        loss_mapes: list[float] = []

        # Finite-sample t-like widening multiplier for small M=3..5 ensembles.
        m_cnt = max(len(self.members), 1)
        z_90 = 1.645 * (1.0 + 1.0 / max(m_cnt, 2))

        for snap in snaps:
            obs = SnapshotObservation(
                step_index=snap.step_index,
                timestamp_label=snap.timestamp_label,
                ambient_temp_c=snap.ambient_temp_c,
                wind_speed_ms=snap.wind_speed_ms,
                solar_irradiance_wm2=snap.solar_irradiance_wm2,
                zone_load_p_mw=snap.zone_load_p_mw,
                zone_load_q_mvar=snap.zone_load_q_mvar,
                zone_gen_p_mw=snap.zone_gen_p_mw,
                outaged_lines=snap.outaged_lines,
            )
            fc = self.predict_snapshot(obs)
            gt_loss = snap.pf_result.total_loss_p_mw
            l_half = z_90 * fc.total_loss_std_mw
            if (fc.total_loss_mean_mw - l_half) <= gt_loss <= (fc.total_loss_mean_mw + l_half):
                loss_hits += 1
            loss_mapes.append(abs(fc.total_loss_mean_mw - gt_loss) / max(abs(gt_loss), 1e-3) * 100.0)

            for lid, gt_p in snap.pf_result.line_p_from_mw.items():
                if lid not in fc.line_p_mean_mw:
                    continue
                mu = fc.line_p_mean_mw[lid]
                sd = fc.line_p_std_mw[lid]
                half = z_90 * sd
                if (mu - half) <= gt_p <= (mu + half):
                    flow_hits += 1
                flow_tot += 1
                flow_errs.append(abs(mu - gt_p))

            for bid, gt_v in snap.pf_result.bus_vm_pu.items():
                if bid not in fc.bus_vm_mean_pu:
                    continue
                mu = fc.bus_vm_mean_pu[bid]
                sd = fc.bus_vm_std_pu[bid]
                half = z_90 * sd
                if (mu - half) <= gt_v <= (mu + half):
                    vm_hits += 1
                vm_tot += 1

        return EnsembleCoverageReport(
            n_eval_steps=len(snaps),
            flow_ci90_coverage=float(flow_hits / max(flow_tot, 1)),
            voltage_ci90_coverage=float(vm_hits / max(vm_tot, 1)),
            total_loss_ci90_coverage=float(loss_hits / len(snaps)),
            mean_flow_mae_mw=float(np.mean(flow_errs)) if flow_errs else 0.0,
            mean_loss_mape_pct=float(np.mean(loss_mapes)) if loss_mapes else 0.0,
        )


def build_calibrated_ensemble(
    observed_grid: GridModel,
    observations: ObservationBundle,
    cal_steps: list[int] | None = None,
    n_members: int = 4,
    seed: int = 42,
    config: CalibrationConfig | None = None,
    load_prior_weights: dict[int, float] | None = None,
) -> CalibratedEnsemble:
    """Build a Randomized MAP ensemble of `n_members` calibrated GridModel hypotheses."""
    base_cfg = config or CalibrationConfig()
    rng = np.random.default_rng(seed)

    # Slightly tighter max_nfev for perturbed members keeps CPU ensemble build fast.
    members: list[EnsembleMember] = []
    raw_costs: list[float] = []
    zone_res_stats: dict[str, float] = {}
    used_steps: list[int] = []

    map_grid: GridModel | None = None
    for m_id in range(max(n_members, 1)):
        m_seed = int(seed + m_id * 101)
        if m_id == 0:
            pert = None
            jitter = 0.0
            m_prior = load_prior_weights
            m_cfg = base_cfg
            start_grid = observed_grid
        else:
            pert = {
                "flow_std_mw": 2.0,
                "vm_std_pu": 0.004,
                "loss_std_mw": 0.6,
            }
            jitter = 0.20
            if load_prior_weights:
                m_prior = {
                    bid: max(1e-3, w * float(np.exp(rng.normal(0.0, 0.10))))
                    for bid, w in load_prior_weights.items()
                }
            else:
                m_prior = None
            m_cfg = base_cfg.model_copy(
                update={
                    "max_cal_snapshots": min(base_cfg.max_cal_snapshots, 2),
                    "max_nfev": max(2, base_cfg.max_nfev // 2),
                }
            )
            start_grid = map_grid if map_grid is not None else observed_grid

        res = calibrate_grid(
            observed_grid=start_grid,
            observations=observations,
            cal_steps=cal_steps,
            config=m_cfg,
            load_prior_weights=m_prior,
            obs_noise_perturbation=pert,
            theta0_jitter_std=jitter,
            seed=m_seed,
        )
        if m_id == 0:
            map_grid = res.calibrated_grid
            zone_res_stats = dict(res.zone_residual_stats)
            used_steps = list(res.cal_steps_used)
        raw_costs.append(res.final_cost)
        members.append(
            EnsembleMember(
                member_id=m_id,
                seed=m_seed,
                calibration_cost=res.final_cost,
                weight=1.0 / max(n_members, 1),
                grid=res.calibrated_grid,
            )
        )

    # Softmax Boltzmann weights anchored on best member cost.
    costs = np.asarray(raw_costs, dtype=float)
    min_c = float(np.min(costs))
    scale = max(float(np.std(costs)), 1.0)
    raw_w = np.exp(-np.clip((costs - min_c) / scale, 0.0, 10.0))
    norm_w = raw_w / max(float(np.sum(raw_w)), 1e-12)
    for m, w in zip(members, norm_w):
        m.weight = float(w)

    ens = CalibratedEnsemble(
        members=members,
        cal_steps=used_steps,
        zone_residual_stats=zone_res_stats,
    )

    # Empirical-Bayes residual RMSE estimated strictly on observed calibration snapshots (never GT).
    step_filter = set(used_steps) if used_steps else None
    cal_obs = [
        s for s in observations.snapshots if (step_filter is None or s.step_index in step_filter)
    ][:3]
    flow_sq: list[float] = []
    vm_sq: list[float] = []
    loss_sq: list[float] = []
    for obs in cal_obs:
        fc = ens.predict_snapshot(obs)
        for lid, p_obs in obs.observed_line_p_from_mw.items():
            if lid in fc.line_p_mean_mw:
                diff = fc.line_p_mean_mw[lid] - p_obs
                flow_sq.append(diff * diff)
        for bid, v_obs in obs.observed_bus_vm_pu.items():
            if bid in fc.bus_vm_mean_pu:
                diff = fc.bus_vm_mean_pu[bid] - v_obs
                vm_sq.append(diff * diff)
        if obs.zone_reported_loss_mw:
            tot_rep = float(sum(obs.zone_reported_loss_mw.values()))
            diff = fc.total_loss_mean_mw - tot_rep
            loss_sq.append(diff * diff)

    ens.cal_flow_rmse_mw = math.sqrt(float(np.mean(flow_sq))) if flow_sq else 0.0
    ens.cal_vm_rmse_pu = math.sqrt(float(np.mean(vm_sq))) if vm_sq else 0.0
    ens.cal_loss_rmse_mw = math.sqrt(float(np.mean(loss_sq))) if loss_sq else 0.0
    return ens
