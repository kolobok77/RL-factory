"""Evolutionary optimization for Phase 5: sep-CMA-ES refinement and MAP-Elites QD archive."""

from __future__ import annotations

import math

import numpy as np
import pandapower as pp
from pydantic import BaseModel, Field

from grid_factory.core.adapters import to_pandapower, use_numba
from grid_factory.core.priors import compute_dlr_adjustments
from grid_factory.core.schema import GridModel, LineSpec, ObservationBundle, Provenance, SnapshotObservation
from grid_factory.inference.calibration import _select_diverse_snapshots, _softmax
from grid_factory.inference.synthesis import synthesize_hidden_corridors
from grid_factory.surrogate.link_completion import (
    CandidateLinkPrediction,
    _eval_obs_mismatch,
    _reference_line_params,
)


class CMAESConfig(BaseModel):
    generations: int = Field(default=6, ge=1)
    pop_size: int = Field(default=8, ge=4)
    sigma0: float = Field(default=0.20, gt=0.0)
    max_cal_snapshots: int = Field(default=2, ge=1)
    max_free_lines: int = Field(default=12, ge=0)
    max_loads_per_zone: int = Field(default=8, ge=2)
    log_impedance_bounds: tuple[float, float] = (-2.5, 2.5)
    w_reg: float = Field(default=0.015, ge=0.0)
    seed: int = 42


class CMAESResult(BaseModel):
    best_grid: GridModel
    initial_cost: float
    final_cost: float
    cost_reduction_pct: float
    generations: int
    n_evaluations: int
    cost_history: list[float] = Field(default_factory=list)


class MAPElitesConfig(BaseModel):
    n_iterations: int = Field(default=14, ge=1)
    max_cal_snapshots: int = Field(default=2, ge=1)
    impedance_sigma_log: float = Field(default=0.18, gt=0.0)
    load_sigma_log: float = Field(default=0.15, gt=0.0)
    max_synthetic_lines: int = Field(default=4, ge=0)
    seed: int = 42


class EliteEntry(BaseModel):
    topo_bin: int
    impedance_bin: int
    cost: float
    n_synthetic_lines: int
    median_r_over_x: float
    mutation_source: str


class MAPElitesResult(BaseModel):
    best_grid: GridModel
    initial_cost: float
    final_cost: float
    cost_reduction_pct: float
    archive_coverage: float
    n_elites: int
    n_evaluations: int
    elites_summary: list[EliteEntry] = Field(default_factory=list)
    elite_grids: list[GridModel] = Field(default_factory=list)


class _FastParamEvaluator:
    """Reusable single-pandapowerNet scalar evaluator for derivative-free parameter search."""

    def __init__(
        self,
        grid: GridModel,
        cal_snaps: list[SnapshotObservation],
        max_free_lines: int = 12,
        max_loads_per_zone: int = 8,
        log_impedance_bounds: tuple[float, float] = (-2.5, 2.5),
        w_reg: float = 0.015,
    ) -> None:
        self.base_grid = grid.clone()
        self.cal_snaps = cal_snaps
        self.w_reg = w_reg
        self.bus_map = self.base_grid.bus_map()
        self.zones = self.base_grid.zones()

        uncertain_lines = [
            ln
            for ln in self.base_grid.lines
            if ln.in_service
            and (
                ln.provenance in (Provenance.INFERRED, Provenance.SYNTHETIC, Provenance.EQUIVALENT)
                or ln.r_uncertainty_rel > 0.01
                or ln.x_uncertainty_rel > 0.01
            )
        ]
        if not uncertain_lines:
            uncertain_lines = [ln for ln in self.base_grid.lines if ln.in_service]
        uncertain_lines.sort(
            key=lambda ln: (ln.r_uncertainty_rel + ln.x_uncertainty_rel, ln.provenance == Provenance.INFERRED),
            reverse=True,
        )
        self.free_lines = uncertain_lines[:max_free_lines]
        self.free_line_ids = [ln.line_id for ln in self.free_lines]
        self.overflow_lines = uncertain_lines[max_free_lines:]
        self.overflow_zones = sorted(
            {self.bus_map[ln.from_bus].zone for ln in self.overflow_lines}
            | {self.bus_map[ln.to_bus].zone for ln in self.overflow_lines}
        )

        self.zone_load_indices: dict[str, list[int]] = {}
        ld_map = {ld.load_id: ld for ld in self.base_grid.loads}
        for z in self.zones:
            idxs = [
                ld.load_id
                for ld in self.base_grid.loads
                if ld.in_service
                and ld.bus in self.bus_map
                and self.bus_map[ld.bus].zone == z
                and abs(ld.p_mw) > 1e-2
            ]
            has_inf = any(ld_map[i].provenance == Provenance.INFERRED for i in idxs)
            if len(idxs) >= 2 and has_inf:
                self.zone_load_indices[z] = idxs[:max_loads_per_zone]

        lo_imp, hi_imp = log_impedance_bounds
        self.n_free = len(self.free_line_ids)
        self.n_oz = len(self.overflow_zones)
        x0_list: list[float] = [0.0, 0.0] * (self.n_free + self.n_oz)
        lb_list: list[float] = [lo_imp, lo_imp] * (self.n_free + self.n_oz)
        ub_list: list[float] = [hi_imp, hi_imp] * (self.n_free + self.n_oz)

        self.load_slices: dict[str, tuple[int, int]] = {}
        for z in sorted(self.zone_load_indices.keys()):
            idxs = self.zone_load_indices[z]
            p_vals = np.array([max(abs(ld_map[i].p_mw), 1e-2) for i in idxs], dtype=float)
            logits = np.log(p_vals / np.sum(p_vals))
            logits = logits - np.mean(logits)
            logits = np.where(np.abs(logits) < 1e-10, 0.0, logits)
            start = len(x0_list)
            x0_list.extend(logits.tolist())
            lb_list.extend([-2.5] * len(logits))
            ub_list.extend([2.5] * len(logits))
            self.load_slices[z] = (start, start + len(logits))

        self.lb = np.array(lb_list, dtype=float)
        self.ub = np.array(ub_list, dtype=float)
        self.x0 = np.clip(np.array(x0_list, dtype=float), self.lb + 1e-4, self.ub - 1e-4) if x0_list else np.zeros(0)

        all_p_obs = [abs(v) for s in cal_snaps for v in s.observed_line_p_from_mw.values()]
        self.flow_scale = max(float(np.median(all_p_obs)) if all_p_obs else 20.0, 15.0)
        self.vm_scale = 0.015
        all_l_obs = [abs(v) for s in cal_snaps for v in s.zone_reported_loss_mw.values()]
        self.loss_scale = max(0.20 * (float(np.median(all_l_obs)) if all_l_obs else 10.0), 1.5)

        self.net = to_pandapower(self.base_grid)
        self.line_pos = {int(lid): pos for pos, lid in enumerate(self.net.line.index.to_numpy())}
        self.base_r = self.net.line["r_ohm_per_km"].to_numpy(copy=True)
        self.base_x = self.net.line["x_ohm_per_km"].to_numpy(copy=True)
        self.base_i = self.net.line["max_i_ka"].to_numpy(copy=True)
        base_ins = self.net.line["in_service"].to_numpy(copy=True)
        self.line_zf = [self.bus_map[int(b)].zone for b in self.net.line["from_bus"]]
        self.line_zt = [self.bus_map[int(b)].zone for b in self.net.line["to_bus"]]
        self.tr_zh = [self.bus_map[int(b)].zone for b in self.net.trafo["hv_bus"]] if len(self.net.trafo) > 0 else []
        self.tr_zl = [self.bus_map[int(b)].zone for b in self.net.trafo["lv_bus"]] if len(self.net.trafo) > 0 else []

        self.load_pos = {int(lid): pos for pos, lid in enumerate(self.net.load.index.to_numpy())}
        self.base_lp = self.net.load["p_mw"].to_numpy(copy=True) if len(self.net.load) > 0 else np.array([])
        self.base_lq = self.net.load["q_mvar"].to_numpy(copy=True) if len(self.net.load) > 0 else np.array([])
        load_zones = np.array([self.bus_map[int(b)].zone for b in self.net.load["bus"]], dtype=object) if len(self.net.load) > 0 else np.array([], dtype=object)
        self.load_masks = {z: (load_zones == z) for z in self.zones}

        self.gen_base_p = {z: 0.0 for z in self.zones}
        for g in self.base_grid.generators:
            if g.in_service and g.bus in self.bus_map:
                self.gen_base_p[self.bus_map[g.bus].zone] += max(g.p_mw, 0.0)
        self.base_gp = self.net.gen["p_mw"].to_numpy(copy=True) if len(self.net.gen) > 0 else np.array([])
        self.base_gmin = self.net.gen["min_p_mw"].to_numpy(copy=True) if len(self.net.gen) > 0 else np.array([])
        self.base_gmax = self.net.gen["max_p_mw"].to_numpy(copy=True) if len(self.net.gen) > 0 else np.array([])
        self.gen_zones = [self.bus_map[int(b)].zone for b in self.net.gen["bus"]] if len(self.net.gen) > 0 else []
        self.gen_slack = self.net.gen["slack"].to_numpy(dtype=bool, copy=True) if len(self.net.gen) > 0 else np.array([], dtype=bool)

        self.snap_dlr_r: list[np.ndarray] = []
        self.snap_dlr_i: list[np.ndarray] = []
        self.snap_ins: list[np.ndarray] = []
        for snap in cal_snaps:
            r_m = np.ones(len(self.base_r), dtype=float)
            i_m = np.ones(len(self.base_i), dtype=float)
            for pos in range(len(self.base_r)):
                ra, ia = compute_dlr_adjustments(max(self.base_r[pos], 1e-6), max(self.base_i[pos], 1e-4), snap.ambient_temp_c, snap.wind_speed_ms)
                r_m[pos] = ra / max(self.base_r[pos], 1e-6) if self.base_r[pos] > 0 else 1.0
                i_m[pos] = ia / max(self.base_i[pos], 1e-4)
            ins = base_ins.copy()
            for lid in snap.outaged_lines:
                if lid in self.line_pos:
                    ins[self.line_pos[lid]] = False
            self.snap_dlr_r.append(r_m)
            self.snap_dlr_i.append(i_m)
            self.snap_ins.append(ins)

        self.warm_vm: list[np.ndarray | None] = [None] * len(cal_snaps)
        self.warm_va: list[np.ndarray | None] = [None] * len(cal_snaps)

    def _unpack_line_mult(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r_m = np.ones(len(self.base_r), dtype=float)
        x_m = np.ones(len(self.base_x), dtype=float)
        for k, lid in enumerate(self.free_line_ids):
            pos = self.line_pos[lid]
            r_m[pos] = math.exp(float(theta[2 * k]))
            x_m[pos] = math.exp(float(theta[2 * k + 1]))
        if self.n_oz > 0:
            oz_idx = {z: 2 * (self.n_free + j) for j, z in enumerate(self.overflow_zones)}
            for ln in self.overflow_lines:
                pos = self.line_pos[ln.line_id]
                idx = oz_idx[self.bus_map[ln.from_bus].zone]
                r_m[pos] = math.exp(float(theta[idx]))
                x_m[pos] = math.exp(float(theta[idx + 1]))
        return r_m, x_m

    def _unpack_loads(self, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp = self.base_lp.copy()
        lq = self.base_lq.copy()
        for z, (st, en) in self.load_slices.items():
            idxs = self.zone_load_indices[z]
            shares = _softmax(theta[st:en])
            pos_arr = np.array([self.load_pos[i] for i in idxs], dtype=int)
            lp[pos_arr] = float(np.sum(self.base_lp[pos_arr])) * shares
            lq[pos_arr] = float(np.sum(self.base_lq[pos_arr])) * shares
        return lp, lq

    def evaluate(self, theta: np.ndarray) -> float:
        if not self.cal_snaps:
            return 0.0
        th = np.clip(theta, self.lb, self.ub) if theta.size else theta
        r_m, x_m = self._unpack_line_mult(th)
        lp_base, lq_base = self._unpack_loads(th)
        cur_r = self.base_r * r_m
        cur_x = self.base_x * x_m

        res_sq = 0.0
        n_terms = 0
        for s_i, snap in enumerate(self.cal_snaps):
            self.net.line["r_ohm_per_km"] = cur_r * self.snap_dlr_r[s_i]
            self.net.line["x_ohm_per_km"] = cur_x
            self.net.line["max_i_ka"] = self.base_i * self.snap_dlr_i[s_i]
            self.net.line["in_service"] = self.snap_ins[s_i]

            if len(self.net.load) > 0:
                lp_s = lp_base.copy()
                lq_s = lq_base.copy()
                for z, m in self.load_masks.items():
                    if not np.any(m):
                        continue
                    czp = float(np.sum(lp_s[m]))
                    czq = float(np.sum(lq_s[m]))
                    if abs(czp) > 1e-6 and z in snap.zone_load_p_mw:
                        lp_s[m] *= snap.zone_load_p_mw[z] / czp
                    if abs(czq) > 1e-6 and z in snap.zone_load_q_mvar:
                        lq_s[m] *= snap.zone_load_q_mvar[z] / czq
                self.net.load["p_mw"] = lp_s
                self.net.load["q_mvar"] = lq_s

            if len(self.net.gen) > 0:
                gp_s = self.base_gp.copy()
                for g_i in range(len(gp_s)):
                    if self.gen_slack[g_i]:
                        continue
                    z = self.gen_zones[g_i]
                    denom = self.gen_base_p.get(z, 0.0)
                    if denom > 1e-6 and z in snap.zone_gen_p_mw:
                        gp_s[g_i] = min(max(gp_s[g_i] * (snap.zone_gen_p_mw[z] / denom), self.base_gmin[g_i]), self.base_gmax[g_i])
                self.net.gen["p_mw"] = gp_s

            converged = False
            try:
                if self.warm_vm[s_i] is not None and self.warm_va[s_i] is not None:
                    self.net.res_bus["vm_pu"] = self.warm_vm[s_i]
                    self.net.res_bus["va_degree"] = self.warm_va[s_i]
                    pp.runpp(self.net, algorithm="nr", init="results", numba=use_numba(), max_iteration=18, tolerance_mva=1e-5)
                    converged = bool(self.net.converged)
                if not converged:
                    pp.runpp(self.net, algorithm="nr", init="auto", numba=use_numba(), max_iteration=28, tolerance_mva=1e-5)
                    converged = bool(self.net.converged)
            except Exception:
                converged = False
            if not converged:
                return 1e6

            self.warm_vm[s_i] = self.net.res_bus["vm_pu"].to_numpy(copy=True)
            self.warm_va[s_i] = self.net.res_bus["va_degree"].to_numpy(copy=True)

            pf_arr = self.net.res_line["p_from_mw"].to_numpy()
            for lid, p_obs in snap.observed_line_p_from_mw.items():
                if lid in self.line_pos:
                    val = float(pf_arr[self.line_pos[lid]])
                    if not math.isfinite(val):
                        return 1e6
                    d = (val - p_obs) / self.flow_scale
                    res_sq += d * d
                    n_terms += 1

            for bid, v_obs in snap.observed_bus_vm_pu.items():
                if bid in self.net.res_bus.index:
                    val = float(self.net.res_bus.loc[bid, "vm_pu"])
                    if not math.isfinite(val):
                        return 1e6
                    d = (val - v_obs) / self.vm_scale
                    res_sq += d * d
                    n_terms += 1

            z_loss = {z: 0.0 for z in self.zones}
            pl_ln = self.net.res_line["pl_mw"].to_numpy()
            for p_i in range(len(pl_ln)):
                pl = float(pl_ln[p_i])
                if math.isfinite(pl):
                    z_loss[self.line_zf[p_i]] += 0.5 * pl
                    z_loss[self.line_zt[p_i]] += 0.5 * pl
            if len(self.net.res_trafo) > 0:
                pl_tr = self.net.res_trafo["pl_mw"].to_numpy()
                for t_i in range(len(pl_tr)):
                    pl = float(pl_tr[t_i])
                    if math.isfinite(pl):
                        z_loss[self.tr_zh[t_i]] += 0.5 * pl
                        z_loss[self.tr_zl[t_i]] += 0.5 * pl
            for z, l_obs in snap.zone_reported_loss_mw.items():
                d = 0.8 * (z_loss.get(z, 0.0) - l_obs) / self.loss_scale
                res_sq += d * d
                n_terms += 1

        data_cost = 0.5 * res_sq / max(n_terms, 1)
        reg_cost = 0.5 * self.w_reg * float(np.mean(th * th)) if th.size > 0 else 0.0
        return float(data_cost + reg_cost)

    def apply_theta(self, theta: np.ndarray) -> GridModel:
        out = self.base_grid.clone()
        th = np.clip(theta, self.lb, self.ub) if theta.size else theta
        r_m, x_m = self._unpack_line_mult(th)
        lp, lq = self._unpack_loads(th)
        for ln in out.lines:
            if ln.line_id in self.line_pos:
                pos = self.line_pos[ln.line_id]
                ln.r_ohm_per_km = max(0.0, float(ln.r_ohm_per_km * r_m[pos]))
                ln.x_ohm_per_km = float(ln.x_ohm_per_km * x_m[pos])
                if ln.line_id in self.free_line_ids or self.bus_map[ln.from_bus].zone in self.overflow_zones:
                    ln.r_uncertainty_rel = min(ln.r_uncertainty_rel, 0.14)
                    ln.x_uncertainty_rel = min(ln.x_uncertainty_rel, 0.14)
        for ld in out.loads:
            if ld.load_id in self.load_pos:
                pos = self.load_pos[ld.load_id]
                ld.p_mw = float(lp[pos])
                ld.q_mvar = float(lq[pos])
        return out


def run_cma_es_refinement(
    grid: GridModel,
    observations: ObservationBundle,
    cal_steps: list[int] | None = None,
    config: CMAESConfig | None = None,
) -> CMAESResult:
    """Refine uncertain impedances and load shares using separable CMA-ES (Ros & Hansen 2008)."""
    cfg = config or CMAESConfig()
    rng = np.random.default_rng(cfg.seed)

    if cal_steps is not None:
        step_set = set(cal_steps)
        raw_snaps = [s for s in observations.snapshots if s.step_index in step_set]
    else:
        raw_snaps = list(observations.snapshots)
    cal_snaps = _select_diverse_snapshots(raw_snaps, cfg.max_cal_snapshots)

    evaluator = _FastParamEvaluator(
        grid,
        cal_snaps,
        max_free_lines=cfg.max_free_lines,
        max_loads_per_zone=cfg.max_loads_per_zone,
        log_impedance_bounds=cfg.log_impedance_bounds,
        w_reg=cfg.w_reg,
    )
    dim = len(evaluator.x0)
    init_cost = evaluator.evaluate(evaluator.x0)
    if dim == 0 or not cal_snaps:
        return CMAESResult(
            best_grid=grid.clone(),
            initial_cost=init_cost,
            final_cost=init_cost,
            cost_reduction_pct=0.0,
            generations=0,
            n_evaluations=1,
            cost_history=[init_cost],
        )

    # sep-CMA-ES hyperparameters.
    lam = max(cfg.pop_size, 4)
    mu = lam // 2
    weights = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    weights = weights / np.sum(weights)
    mu_eff = 1.0 / float(np.sum(weights * weights))

    c_sigma = (mu_eff + 2.0) / (dim + mu_eff + 5.0)
    d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (dim + 1.0)) - 1.0) + c_sigma
    c_c = (4.0 + mu_eff / dim) / (dim + 4.0 + 2.0 * mu_eff / dim)
    c_1 = 2.0 / ((dim + 1.3) ** 2 + mu_eff)
    c_mu = min(1.0 - c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dim + 2.0) ** 2 + mu_eff))
    # Separable diagonal boost per Ros & Hansen (2008).
    c_1_sep = min(1.0, c_1 * (dim + 2.0) / 3.0)
    c_mu_sep = min(1.0 - c_1_sep, c_mu * (dim + 2.0) / 3.0)
    chi_n = math.sqrt(dim) * (1.0 - 1.0 / (4.0 * dim) + 1.0 / (21.0 * dim * dim))

    mean = evaluator.x0.copy()
    sigma = float(cfg.sigma0)
    c_diag = np.ones(dim, dtype=float)
    p_sigma = np.zeros(dim, dtype=float)
    p_c = np.zeros(dim, dtype=float)

    best_theta = mean.copy()
    best_cost = init_cost
    n_evals = 1
    cost_history: list[float] = [init_cost]

    for gen in range(cfg.generations):
        sqrt_c = np.sqrt(np.maximum(c_diag, 1e-8))
        z_samples = rng.normal(0.0, 1.0, size=(lam, dim))
        candidates = np.clip(mean + sigma * (z_samples * sqrt_c), evaluator.lb, evaluator.ub)
        costs = np.array([evaluator.evaluate(candidates[i]) for i in range(lam)], dtype=float)
        n_evals += lam

        order = np.argsort(costs)
        if costs[order[0]] < best_cost:
            best_cost = float(costs[order[0]])
            best_theta = candidates[order[0]].copy()
        cost_history.append(best_cost)

        top_idx = order[:mu]
        old_mean = mean
        mean = np.sum(weights[:, None] * candidates[top_idx], axis=0)
        y_w = (mean - old_mean) / max(sigma, 1e-12)
        inv_sqrt_c = 1.0 / np.maximum(sqrt_c, 1e-8)

        p_sigma = (1.0 - c_sigma) * p_sigma + math.sqrt(c_sigma * (2.0 - c_sigma) * mu_eff) * (inv_sqrt_c * y_w)
        norm_ps = float(np.linalg.norm(p_sigma))
        h_sig = 1.0 if norm_ps / math.sqrt(max(1.0 - (1.0 - c_sigma) ** (2 * (gen + 1)), 1e-12)) < (1.4 + 2.0 / (dim + 1.0)) * chi_n else 0.0
        p_c = (1.0 - c_c) * p_c + h_sig * math.sqrt(c_c * (2.0 - c_c) * mu_eff) * y_w

        y_top = (candidates[top_idx] - old_mean) / max(sigma, 1e-12)
        rank_mu = np.sum(weights[:, None] * (y_top * y_top), axis=0)
        c_diag = (1.0 - c_1_sep - c_mu_sep) * c_diag + c_1_sep * (p_c * p_c + (1.0 - h_sig) * c_c * (2.0 - c_c) * c_diag) + c_mu_sep * rank_mu
        c_diag = np.clip(c_diag, 1e-4, 25.0)
        sigma = float(np.clip(sigma * math.exp((c_sigma / d_sigma) * (norm_ps / chi_n - 1.0)), 1e-3, 1.5))

    best_grid = evaluator.apply_theta(best_theta) if best_cost < init_cost else grid.clone()
    final_cost = min(best_cost, init_cost)
    red_pct = ((init_cost - final_cost) / max(init_cost, 1e-9)) * 100.0
    return CMAESResult(
        best_grid=best_grid,
        initial_cost=float(init_cost),
        final_cost=float(final_cost),
        cost_reduction_pct=float(red_pct),
        generations=cfg.generations,
        n_evaluations=n_evals,
        cost_history=cost_history,
    )


def _compute_behavioral_descriptor(grid: GridModel) -> tuple[int, int, int, float]:
    """Return (topo_bin in 0..2, impedance_bin in 0..3, n_synth, median_r_over_x)."""
    n_synth = sum(1 for ln in grid.lines if ln.in_service and ln.provenance == Provenance.SYNTHETIC)
    topo_bin = min(n_synth, 2)
    ratios = [
        ln.r_ohm_per_km / max(abs(ln.x_ohm_per_km), 1e-4)
        for ln in grid.lines
        if ln.in_service and (ln.provenance in (Provenance.INFERRED, Provenance.SYNTHETIC) or ln.r_uncertainty_rel > 0.01)
    ]
    if not ratios:
        ratios = [ln.r_ohm_per_km / max(abs(ln.x_ohm_per_km), 1e-4) for ln in grid.lines if ln.in_service]
    med_rx = float(np.median(ratios)) if ratios else 0.2
    if med_rx < 0.12:
        imp_bin = 0
    elif med_rx < 0.22:
        imp_bin = 1
    elif med_rx < 0.38:
        imp_bin = 2
    else:
        imp_bin = 3
    return topo_bin, imp_bin, n_synth, med_rx


class MAPElitesArchive:
    """2D Quality-Diversity archive indexed by (topo_bin, impedance_bin)."""

    TOTAL_CELLS = 3 * 4

    def __init__(self) -> None:
        self._cells: dict[tuple[int, int], tuple[EliteEntry, GridModel]] = {}

    def try_add(self, grid: GridModel, cost: float, mutation_source: str) -> bool:
        tb, ib, n_synth, med_rx = _compute_behavioral_descriptor(grid)
        key = (tb, ib)
        if key not in self._cells or cost < self._cells[key][0].cost:
            entry = EliteEntry(
                topo_bin=tb,
                impedance_bin=ib,
                cost=float(cost),
                n_synthetic_lines=n_synth,
                median_r_over_x=float(med_rx),
                mutation_source=mutation_source,
            )
            self._cells[key] = (entry, grid.clone())
            return True
        return False

    def sample(self, rng: np.random.Generator) -> GridModel:
        keys = list(self._cells.keys())
        chosen = keys[int(rng.integers(0, len(keys)))]
        return self._cells[chosen][1].clone()

    def best(self) -> tuple[EliteEntry, GridModel]:
        entry, g = min(self._cells.values(), key=lambda pair: pair[0].cost)
        return entry, g.clone()

    @property
    def coverage(self) -> float:
        return len(self._cells) / float(self.TOTAL_CELLS)

    def summaries(self) -> tuple[list[EliteEntry], list[GridModel]]:
        ordered = sorted(self._cells.values(), key=lambda pair: pair[0].cost)
        return [e for e, _ in ordered], [g.clone() for _, g in ordered]


def _mutate_grid(
    parent: GridModel,
    rng: np.random.Generator,
    observations: ObservationBundle,
    cfg: MAPElitesConfig,
    candidate_links: list[CandidateLinkPrediction] | None,
) -> tuple[GridModel, str]:
    g = parent.clone()
    bus_map = g.bus_map()
    op = str(rng.choice(["perturb_impedances", "perturb_load_shares", "add_or_tune_corridor", "hybrid_mutate"]))

    def _do_imp(sigma: float) -> None:
        targets = [
            ln
            for ln in g.lines
            if ln.in_service and (ln.provenance in (Provenance.INFERRED, Provenance.SYNTHETIC) or ln.r_uncertainty_rel > 0.01)
        ]
        if not targets:
            targets = [ln for ln in g.lines if ln.in_service]
        if not targets:
            return
        k = max(1, min(len(targets), max(2, len(targets) // 3)))
        chosen_idx = rng.choice(len(targets), size=k, replace=False)
        for idx in chosen_idx:
            ln = targets[int(idx)]
            if ln.r_ohm_per_km > 0.0:
                ln.r_ohm_per_km = float(max(1e-5, ln.r_ohm_per_km * math.exp(float(rng.normal(0.0, sigma)))))
            ln.x_ohm_per_km = float(max(1e-4, abs(ln.x_ohm_per_km) * math.exp(float(rng.normal(0.0, sigma)))))

    def _do_loads(sigma: float) -> None:
        for z in g.zones():
            z_loads = [ld for ld in g.loads if ld.in_service and ld.bus in bus_map and bus_map[ld.bus].zone == z]
            if len(z_loads) < 2 or not any(ld.provenance == Provenance.INFERRED for ld in z_loads):
                continue
            tot_p = sum(ld.p_mw for ld in z_loads)
            tot_q = sum(ld.q_mvar for ld in z_loads)
            if abs(tot_p) < 1e-4:
                continue
            w = np.array([max(abs(ld.p_mw), 1e-2) * math.exp(float(rng.normal(0.0, sigma))) for ld in z_loads], dtype=float)
            shares = w / float(np.sum(w))
            for ld, sh in zip(z_loads, shares):
                ld.p_mw = float(tot_p * sh)
                ld.q_mvar = float(tot_q * sh)

    if op == "perturb_impedances":
        _do_imp(cfg.impedance_sigma_log)
    elif op == "perturb_load_shares":
        _do_loads(cfg.load_sigma_log)
    elif op == "hybrid_mutate":
        _do_imp(cfg.impedance_sigma_log * 0.65)
        _do_loads(cfg.load_sigma_log * 0.65)
    else:
        synth_lines = [ln for ln in g.lines if ln.in_service and ln.provenance == Provenance.SYNTHETIC]
        if synth_lines and (len(synth_lines) >= cfg.max_synthetic_lines or rng.random() < 0.5):
            target_ln = synth_lines[int(rng.integers(0, len(synth_lines)))]
            if rng.random() < 0.35:
                g.lines = [ln for ln in g.lines if ln.line_id != target_ln.line_id]
            else:
                mult = float(math.exp(rng.normal(0.0, 0.35)))
                target_ln.r_ohm_per_km = float(max(1e-5, target_ln.r_ohm_per_km * mult))
                target_ln.x_ohm_per_km = float(max(1e-4, target_ln.x_ohm_per_km * mult))
        elif len(synth_lines) < cfg.max_synthetic_lines:
            existing_pairs = {(min(ln.from_bus, ln.to_bus), max(ln.from_bus, ln.to_bus)) for ln in g.lines if ln.in_service}
            existing_pairs |= {(min(tr.hv_bus, tr.lv_bus), max(tr.hv_bus, tr.lv_bus)) for tr in g.transformers if tr.in_service}
            added = False
            if candidate_links:
                avail = [
                    p
                    for p in candidate_links
                    if p.from_bus != p.to_bus
                    and (min(p.from_bus, p.to_bus), max(p.from_bus, p.to_bus)) not in existing_pairs
                    and p.from_bus in bus_map
                    and p.to_bus in bus_map
                ]
                if avail:
                    pick = avail[int(rng.integers(0, len(avail)))]
                    _r_ref, _x_ref, c_ref, i_ref, _len_ref = _reference_line_params(g, bus_map[pick.from_bus].vn_kv)
                    next_id = max((ln.line_id for ln in g.lines), default=-1) + 1
                    scale = float(rng.choice([0.7, 1.0, 1.6]))
                    g.lines.append(
                        LineSpec(
                            line_id=next_id,
                            name=f"MECorridor_{pick.from_bus}_{pick.to_bus}",
                            from_bus=pick.from_bus,
                            to_bus=pick.to_bus,
                            length_km=pick.predicted_length_km,
                            r_ohm_per_km=max(pick.predicted_r_ohm_per_km * scale, 1e-5),
                            x_ohm_per_km=max(pick.predicted_x_ohm_per_km * scale, 1e-4),
                            c_nf_per_km=c_ref * 0.5,
                            max_i_ka=i_ref,
                            in_service=True,
                            provenance=Provenance.SYNTHETIC,
                            r_uncertainty_rel=0.50,
                            x_uncertainty_rel=0.50,
                        )
                    )
                    added = True
            if not added:
                aug, new_lns = synthesize_hidden_corridors(g, observations, max_candidates=1)
                if new_lns:
                    g = aug
                else:
                    _do_imp(cfg.impedance_sigma_log)
    return g, op


def run_map_elites_search(
    grid: GridModel,
    observations: ObservationBundle,
    cal_steps: list[int] | None = None,
    candidate_links: list[CandidateLinkPrediction] | None = None,
    config: MAPElitesConfig | None = None,
) -> MAPElitesResult:
    """Explore diverse topology + impedance loss-regime hypotheses via MAP-Elites."""
    cfg = config or MAPElitesConfig()
    rng = np.random.default_rng(cfg.seed)

    if cal_steps is not None:
        step_set = set(cal_steps)
        raw_snaps = [s for s in observations.snapshots if s.step_index in step_set]
    else:
        raw_snaps = list(observations.snapshots)
    cal_snaps = _select_diverse_snapshots(raw_snaps, cfg.max_cal_snapshots)

    archive = MAPElitesArchive()
    ok0, init_cost = _eval_obs_mismatch(grid, cal_snaps)
    if not ok0:
        return MAPElitesResult(
            best_grid=grid.clone(),
            initial_cost=1e12,
            final_cost=1e12,
            cost_reduction_pct=0.0,
            archive_coverage=0.0,
            n_elites=0,
            n_evaluations=1,
        )
    archive.try_add(grid, init_cost, mutation_source="seed")
    n_evals = 1

    for _ in range(cfg.n_iterations):
        parent = archive.sample(rng)
        child, op_name = _mutate_grid(parent, rng, observations, cfg, candidate_links)
        ok_c, cost_c = _eval_obs_mismatch(child, cal_snaps)
        n_evals += 1
        if ok_c and math.isfinite(cost_c):
            archive.try_add(child, cost_c, mutation_source=op_name)

    best_entry, best_grid = archive.best()
    entries, grids = archive.summaries()
    final_cost = min(best_entry.cost, init_cost)
    red_pct = ((init_cost - final_cost) / max(init_cost, 1e-9)) * 100.0
    return MAPElitesResult(
        best_grid=best_grid if best_entry.cost <= init_cost else grid.clone(),
        initial_cost=float(init_cost),
        final_cost=float(final_cost),
        cost_reduction_pct=float(red_pct),
        archive_coverage=float(archive.coverage),
        n_elites=len(entries),
        n_evaluations=n_evals,
        elites_summary=entries,
        elite_grids=grids,
    )
