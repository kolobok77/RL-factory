"""Fast multi-snapshot physics-informed calibration reusing a single pandapowerNet."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandapower as pp
from pydantic import BaseModel, Field
from scipy.optimize import least_squares

from grid_factory.core.adapters import to_pandapower, use_numba
from grid_factory.core.priors import compute_dlr_adjustments
from grid_factory.core.schema import GridModel, ObservationBundle, Provenance, SnapshotObservation
from grid_factory.inference.synthesis import disaggregate_zonal_loads


class CalibrationConfig(BaseModel):
    max_cal_snapshots: int = Field(default=3, ge=1)
    max_free_lines: int = Field(default=16, ge=0)
    max_loads_per_zone: int = Field(default=8, ge=2)
    optimize_load_weights: bool = True
    log_impedance_bounds: tuple[float, float] = (-3.0, 3.0)
    w_flow: float = Field(default=1.0, ge=0.0)
    w_q_flow: float = Field(default=0.35, ge=0.0)
    w_vm: float = Field(default=1.0, ge=0.0)
    w_loss: float = Field(default=0.8, ge=0.0)
    w_reg: float = Field(default=0.02, ge=0.0)
    loss_huber_scale: float = Field(default=1.5, gt=0.0)
    max_nfev: int = Field(default=7, ge=2)


class CalibrationResult(BaseModel):
    calibrated_grid: GridModel
    initial_cost: float
    final_cost: float
    cost_reduction_pct: float
    n_fev: int
    success: bool
    cal_steps_used: list[int] = Field(default_factory=list)
    zone_residual_stats: dict[str, float] = Field(default_factory=dict)


def _select_diverse_snapshots(
    snapshots: list[SnapshotObservation],
    max_k: int,
) -> list[SnapshotObservation]:
    if len(snapshots) <= max_k:
        return list(snapshots)
    # Sort by total observed load and pick min, max, and evenly spaced interior points.
    ordered = sorted(snapshots, key=lambda s: sum(s.zone_load_p_mw.values()))
    indices = np.unique(np.round(np.linspace(0, len(ordered) - 1, max_k)).astype(int))
    chosen = [ordered[int(i)] for i in indices]
    chosen.sort(key=lambda s: s.step_index)
    return chosen


def _perturb_observations(
    snaps: list[SnapshotObservation],
    perturbation: dict[str, Any] | None,
    rng: np.random.Generator,
) -> list[SnapshotObservation]:
    if not perturbation:
        return snaps
    flow_std = float(perturbation.get("flow_std_mw", 0.0))
    vm_std = float(perturbation.get("vm_std_pu", 0.0))
    loss_std = float(perturbation.get("loss_std_mw", 0.0))
    out: list[SnapshotObservation] = []
    for s in snaps:
        sc = s.model_copy(deep=True)
        if flow_std > 0:
            sc.observed_line_p_from_mw = {
                k: float(v + rng.normal(0.0, flow_std)) for k, v in sc.observed_line_p_from_mw.items()
            }
            sc.observed_line_q_from_mvar = {
                k: float(v + rng.normal(0.0, flow_std)) for k, v in sc.observed_line_q_from_mvar.items()
            }
        if vm_std > 0:
            sc.observed_bus_vm_pu = {
                k: float(v + rng.normal(0.0, vm_std)) for k, v in sc.observed_bus_vm_pu.items()
            }
        if loss_std > 0:
            sc.zone_reported_loss_mw = {
                k: max(0.0, float(v + rng.normal(0.0, loss_std))) for k, v in sc.zone_reported_loss_mw.items()
            }
        out.append(sc)
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(np.clip(shifted, -20.0, 20.0))
    return exps / np.maximum(np.sum(exps), 1e-12)


def calibrate_grid(
    observed_grid: GridModel,
    observations: ObservationBundle,
    cal_steps: list[int] | None = None,
    config: CalibrationConfig | None = None,
    load_prior_weights: dict[int, float] | None = None,
    obs_noise_perturbation: dict[str, Any] | None = None,
    theta0_jitter_std: float = 0.0,
    seed: int = 42,
) -> CalibrationResult:
    """Calibrate uncertain line impedances and zonal load shares across diverse snapshots."""
    cfg = config or CalibrationConfig()
    rng = np.random.default_rng(seed)

    # Filter calibration snapshots.
    if cal_steps is not None:
        step_set = set(cal_steps)
        raw_snaps = [s for s in observations.snapshots if s.step_index in step_set]
    else:
        raw_snaps = list(observations.snapshots)
    if not raw_snaps:
        return CalibrationResult(
            calibrated_grid=observed_grid.clone(),
            initial_cost=0.0,
            final_cost=0.0,
            cost_reduction_pct=0.0,
            n_fev=0,
            success=False,
        )

    cal_snaps = _select_diverse_snapshots(raw_snaps, cfg.max_cal_snapshots)
    cal_snaps = _perturb_observations(cal_snaps, obs_noise_perturbation, rng)

    work_grid = observed_grid.clone()
    if load_prior_weights:
        bus_map0 = work_grid.bus_map()
        z_lp: dict[str, float] = {z: 0.0 for z in work_grid.zones()}
        z_lq: dict[str, float] = {z: 0.0 for z in work_grid.zones()}
        for ld in work_grid.loads:
            if ld.in_service and ld.bus in bus_map0:
                z = bus_map0[ld.bus].zone
                z_lp[z] += ld.p_mw
                z_lq[z] += ld.q_mvar
        work_grid = disaggregate_zonal_loads(work_grid, z_lp, z_lq, bus_weights=load_prior_weights)

    bus_map = work_grid.bus_map()
    zones = work_grid.zones()

    # Determine free lines: prioritize INFERRED/SYNTHETIC/uncertain lines; fallback to all lines up to max_free_lines.
    uncertain_lines = [
        ln
        for ln in work_grid.lines
        if ln.in_service
        and (
            ln.provenance in (Provenance.INFERRED, Provenance.SYNTHETIC, Provenance.EQUIVALENT)
            or ln.r_uncertainty_rel > 0.01
            or ln.x_uncertainty_rel > 0.01
        )
    ]
    if not uncertain_lines:
        uncertain_lines = [ln for ln in work_grid.lines if ln.in_service]

    # Sort so highest-uncertainty lines get individual (log_r, log_x) parameters.
    uncertain_lines.sort(
        key=lambda ln: (ln.r_uncertainty_rel + ln.x_uncertainty_rel, ln.provenance == Provenance.INFERRED),
        reverse=True,
    )
    free_lines = uncertain_lines[: cfg.max_free_lines]
    free_line_ids = [ln.line_id for ln in free_lines]
    overflow_lines = uncertain_lines[cfg.max_free_lines :]

    # Overflow lines share per-zone (log_r, log_x) multipliers.
    overflow_zones = sorted(
        {bus_map[ln.from_bus].zone for ln in overflow_lines}
        | {bus_map[ln.to_bus].zone for ln in overflow_lines}
    )

    # Identify zones whose loads are inferred/disaggregated so softmax load shares can be optimized.
    zone_load_indices: dict[str, list[int]] = {}
    zone_load_init_p: dict[str, np.ndarray] = {}
    if cfg.optimize_load_weights:
        for z in zones:
            idxs = [
                ld.load_id
                for ld in work_grid.loads
                if ld.in_service
                and ld.bus in bus_map
                and bus_map[ld.bus].zone == z
                and abs(ld.p_mw) > 1e-2
            ]
            # Only optimize zones with >= 2 loads and at least one INFERRED load.
            has_inferred = any(
                ld.provenance == Provenance.INFERRED
                for ld in work_grid.loads
                if ld.load_id in idxs
            )
            if len(idxs) >= 2 and has_inferred:
                chosen_idxs = idxs[: cfg.max_loads_per_zone]
                ld_map = {ld.load_id: ld for ld in work_grid.loads}
                p_vals = np.array([max(abs(ld_map[i].p_mw), 1e-2) for i in chosen_idxs], dtype=float)
                zone_load_indices[z] = chosen_idxs
                zone_load_init_p[z] = p_vals

    # Parameter vector layout:
    # [free_line (log_r, log_x) * n_free, overflow_zone (log_r, log_x) * n_oz, zone_load_logits...]
    n_free = len(free_line_ids)
    n_oz = len(overflow_zones)
    lo_imp, hi_imp = cfg.log_impedance_bounds

    lb_list: list[float] = [lo_imp, lo_imp] * (n_free + n_oz)
    ub_list: list[float] = [hi_imp, hi_imp] * (n_free + n_oz)
    x0_list: list[float] = [0.0, 0.0] * (n_free + n_oz)

    load_slices: dict[str, tuple[int, int]] = {}
    for z in sorted(zone_load_indices.keys()):
        p_init = zone_load_init_p[z]
        logits = np.log(p_init / np.sum(p_init))
        logits = logits - np.mean(logits)
        logits = np.where(np.abs(logits) < 1e-10, 0.0, logits)
        start = len(x0_list)
        x0_list.extend(logits.tolist())
        lb_list.extend([-2.5] * len(logits))
        ub_list.extend([2.5] * len(logits))
        load_slices[z] = (start, start + len(logits))

    x0 = np.array(x0_list, dtype=float)
    lb = np.array(lb_list, dtype=float)
    ub = np.array(ub_list, dtype=float)

    if len(x0) == 0:
        return CalibrationResult(
            calibrated_grid=work_grid,
            initial_cost=0.0,
            final_cost=0.0,
            cost_reduction_pct=0.0,
            n_fev=0,
            success=True,
            cal_steps_used=[s.step_index for s in cal_snaps],
        )

    if theta0_jitter_std > 0.0:
        jitter = rng.normal(0.0, theta0_jitter_std, size=len(x0))
        x0 = x0 + jitter
    x0 = np.clip(x0, lb + 1e-3, ub - 1e-3)

    # Precompute normalization scales from observations.
    all_p_obs = [abs(v) for s in cal_snaps for v in s.observed_line_p_from_mw.values()]
    flow_scale = max(float(np.median(all_p_obs)) if all_p_obs else 20.0, 15.0)
    vm_scale = 0.015
    all_loss_obs = [abs(v) for s in cal_snaps for v in s.zone_reported_loss_mw.values()]
    loss_scale = max(0.20 * (float(np.median(all_loss_obs)) if all_loss_obs else 10.0), 1.5)

    # Build ONE pandapowerNet to reuse across every residual evaluation.
    net = to_pandapower(work_grid)
    line_index_arr = net.line.index.to_numpy()
    line_pos = {int(lid): pos for pos, lid in enumerate(line_index_arr)}
    base_r = net.line["r_ohm_per_km"].to_numpy(copy=True)
    base_x = net.line["x_ohm_per_km"].to_numpy(copy=True)
    base_i = net.line["max_i_ka"].to_numpy(copy=True)
    base_line_in_service = net.line["in_service"].to_numpy(copy=True)
    line_zone_from = np.array([bus_map[int(b)].zone for b in net.line["from_bus"]], dtype=object)
    line_zone_to = np.array([bus_map[int(b)].zone for b in net.line["to_bus"]], dtype=object)

    trafo_zone_hv = (
        np.array([bus_map[int(b)].zone for b in net.trafo["hv_bus"]], dtype=object)
        if len(net.trafo) > 0
        else np.array([], dtype=object)
    )
    trafo_zone_lv = (
        np.array([bus_map[int(b)].zone for b in net.trafo["lv_bus"]], dtype=object)
        if len(net.trafo) > 0
        else np.array([], dtype=object)
    )

    # Precompute base load tables and zone masks.
    load_index_arr = net.load.index.to_numpy()
    load_pos = {int(lid): pos for pos, lid in enumerate(load_index_arr)}
    base_load_p = net.load["p_mw"].to_numpy(copy=True)
    base_load_q = net.load["q_mvar"].to_numpy(copy=True)
    load_zones = np.array([bus_map[int(b)].zone for b in net.load["bus"]], dtype=object)
    load_zone_masks = {z: (load_zones == z) for z in zones}

    # Precompute base gen dispatch including slack base power (mirrors evaluator.py!).
    gen_base_p_by_zone: dict[str, float] = {z: 0.0 for z in zones}
    for g in work_grid.generators:
        if g.in_service and g.bus in bus_map:
            gen_base_p_by_zone[bus_map[g.bus].zone] += max(g.p_mw, 0.0)
    base_gen_p = net.gen["p_mw"].to_numpy(copy=True) if len(net.gen) > 0 else np.array([])
    base_gen_min = net.gen["min_p_mw"].to_numpy(copy=True) if len(net.gen) > 0 else np.array([])
    base_gen_max = net.gen["max_p_mw"].to_numpy(copy=True) if len(net.gen) > 0 else np.array([])
    gen_zones = (
        np.array([bus_map[int(b)].zone for b in net.gen["bus"]], dtype=object)
        if len(net.gen) > 0
        else np.array([], dtype=object)
    )
    gen_is_slack = (
        net.gen["slack"].to_numpy(dtype=bool, copy=True) if len(net.gen) > 0 else np.array([], dtype=bool)
    )

    # Precompute DLR multipliers for each calibration snapshot so inner loop avoids Python math loops.
    snap_dlr_r: list[np.ndarray] = []
    snap_dlr_i: list[np.ndarray] = []
    snap_in_service: list[np.ndarray] = []
    for snap in cal_snaps:
        r_mult_arr = np.ones(len(base_r), dtype=float)
        i_mult_arr = np.ones(len(base_i), dtype=float)
        for pos in range(len(base_r)):
            r_adj, i_adj = compute_dlr_adjustments(
                max(base_r[pos], 1e-6),
                max(base_i[pos], 1e-4),
                snap.ambient_temp_c,
                snap.wind_speed_ms,
            )
            r_mult_arr[pos] = r_adj / max(base_r[pos], 1e-6) if base_r[pos] > 0 else 1.0
            i_mult_arr[pos] = i_adj / max(base_i[pos], 1e-4)
        snap_dlr_r.append(r_mult_arr)
        snap_dlr_i.append(i_mult_arr)
        out_set = set(snap.outaged_lines)
        ins = base_line_in_service.copy()
        for lid in out_set:
            if lid in line_pos:
                ins[line_pos[lid]] = False
        snap_in_service.append(ins)

    # Determine fixed residual vector length.
    n_obs_entries = sum(
        len(s.observed_line_p_from_mw)
        + len(s.observed_line_q_from_mvar)
        + len(s.observed_bus_vm_pu)
        + len(s.zone_reported_loss_mw)
        for s in cal_snaps
    )
    n_total_res = n_obs_entries + len(x0)

    warm_vm_by_snap: list[np.ndarray | None] = [None] * len(cal_snaps)
    warm_va_by_snap: list[np.ndarray | None] = [None] * len(cal_snaps)
    last_zone_res: dict[str, list[float]] = {z: [] for z in zones}

    def _unpack_line_multipliers(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r_m = np.ones(len(base_r), dtype=float)
        x_m = np.ones(len(base_x), dtype=float)
        for k, lid in enumerate(free_line_ids):
            pos = line_pos[lid]
            r_m[pos] = math.exp(float(theta[2 * k]))
            x_m[pos] = math.exp(float(theta[2 * k + 1]))
        if n_oz > 0:
            oz_pos_map = {z: 2 * (n_free + j) for j, z in enumerate(overflow_zones)}
            for ln in overflow_lines:
                pos = line_pos[ln.line_id]
                z = bus_map[ln.from_bus].zone
                idx = oz_pos_map[z]
                r_m[pos] = math.exp(float(theta[idx]))
                x_m[pos] = math.exp(float(theta[idx + 1]))
        return r_m, x_m

    def _unpack_load_arrays(theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lp = base_load_p.copy()
        lq = base_load_q.copy()
        for z, (st, en) in load_slices.items():
            idxs = zone_load_indices[z]
            shares = _softmax(theta[st:en])
            # Total P and Q represented by this subset of loads.
            pos_arr = np.array([load_pos[i] for i in idxs], dtype=int)
            tot_p = float(np.sum(base_load_p[pos_arr]))
            tot_q = float(np.sum(base_load_q[pos_arr]))
            lp[pos_arr] = tot_p * shares
            lq[pos_arr] = tot_q * shares
        return lp, lq

    def _residuals(theta: np.ndarray) -> np.ndarray:
        nonlocal last_zone_res
        r_m, x_m = _unpack_line_multipliers(theta)
        lp_base_vec, lq_base_vec = _unpack_load_arrays(theta)
        cur_r_nom = base_r * r_m
        cur_x_nom = base_x * x_m

        res_list: list[float] = []
        z_res_acc: dict[str, list[float]] = {z: [] for z in zones}

        for s_i, snap in enumerate(cal_snaps):
            net.line["r_ohm_per_km"] = cur_r_nom * snap_dlr_r[s_i]
            net.line["x_ohm_per_km"] = cur_x_nom
            net.line["max_i_ka"] = base_i * snap_dlr_i[s_i]
            net.line["in_service"] = snap_in_service[s_i]

            # Scale nodal loads to match observed zone totals.
            lp_step = lp_base_vec.copy()
            lq_step = lq_base_vec.copy()
            for z in zones:
                mask = load_zone_masks[z]
                if not np.any(mask):
                    continue
                cur_zp = float(np.sum(lp_step[mask]))
                cur_zq = float(np.sum(lq_step[mask]))
                if abs(cur_zp) > 1e-6 and z in snap.zone_load_p_mw:
                    lp_step[mask] *= snap.zone_load_p_mw[z] / cur_zp
                if abs(cur_zq) > 1e-6 and z in snap.zone_load_q_mvar:
                    lq_step[mask] *= snap.zone_load_q_mvar[z] / cur_zq
            net.load["p_mw"] = lp_step
            net.load["q_mvar"] = lq_step

            # Scale non-slack generators using slack-aware zonal denominator.
            if len(net.gen) > 0:
                gp_step = base_gen_p.copy()
                for g_pos in range(len(gp_step)):
                    if gen_is_slack[g_pos]:
                        continue
                    z = str(gen_zones[g_pos])
                    denom = gen_base_p_by_zone.get(z, 0.0)
                    if denom > 1e-6 and z in snap.zone_gen_p_mw:
                        val = gp_step[g_pos] * (snap.zone_gen_p_mw[z] / denom)
                        gp_step[g_pos] = min(max(val, base_gen_min[g_pos]), base_gen_max[g_pos])
                net.gen["p_mw"] = gp_step

            converged = False
            try:
                if warm_vm_by_snap[s_i] is not None and warm_va_by_snap[s_i] is not None:
                    net.res_bus["vm_pu"] = warm_vm_by_snap[s_i]
                    net.res_bus["va_degree"] = warm_va_by_snap[s_i]
                    pp.runpp(net, algorithm="nr", init="results", numba=use_numba(), max_iteration=20, tolerance_mva=1e-6)
                    converged = bool(net.converged)
                if not converged:
                    pp.runpp(net, algorithm="nr", init="auto", numba=use_numba(), max_iteration=30, tolerance_mva=1e-6)
                    converged = bool(net.converged)
            except Exception:
                converged = False

            if not converged:
                return np.full(n_total_res, 25.0, dtype=float)

            warm_vm_by_snap[s_i] = net.res_bus["vm_pu"].to_numpy(copy=True)
            warm_va_by_snap[s_i] = net.res_bus["va_degree"].to_numpy(copy=True)

            # Line P_from and Q_from residuals.
            res_line_p = net.res_line["p_from_mw"]
            res_line_q = net.res_line["q_from_mvar"]
            for lid, p_obs in snap.observed_line_p_from_mw.items():
                p_hat = float(res_line_p.loc[lid]) if lid in res_line_p.index else 0.0
                r_val = cfg.w_flow * (p_hat - p_obs) / flow_scale
                if not math.isfinite(r_val):
                    r_val = 25.0
                res_list.append(r_val)
                if lid in line_pos:
                    z_res_acc[str(line_zone_from[line_pos[lid]])].append(abs(r_val))
            for lid, q_obs in snap.observed_line_q_from_mvar.items():
                q_hat = float(res_line_q.loc[lid]) if lid in res_line_q.index else 0.0
                r_val = cfg.w_q_flow * (q_hat - q_obs) / flow_scale
                res_list.append(r_val if math.isfinite(r_val) else 25.0)

            # Bus voltage residuals.
            res_vm = net.res_bus["vm_pu"]
            for bid, v_obs in snap.observed_bus_vm_pu.items():
                v_hat = float(res_vm.loc[bid]) if bid in res_vm.index else 1.0
                r_val = cfg.w_vm * (v_hat - v_obs) / vm_scale
                if not math.isfinite(r_val):
                    r_val = 25.0
                res_list.append(r_val)
                if bid in bus_map:
                    z_res_acc[bus_map[bid].zone].append(abs(r_val))

            # Zonal loss residuals (50/50 split on inter-zone branches).
            z_loss_hat: dict[str, float] = {z: 0.0 for z in zones}
            pl_line = net.res_line["pl_mw"].to_numpy()
            for pos in range(len(pl_line)):
                pl = float(pl_line[pos])
                if not math.isfinite(pl):
                    continue
                zf = str(line_zone_from[pos])
                zt = str(line_zone_to[pos])
                if zf == zt:
                    z_loss_hat[zf] += pl
                else:
                    z_loss_hat[zf] += 0.5 * pl
                    z_loss_hat[zt] += 0.5 * pl
            if len(net.res_trafo) > 0:
                pl_tr = net.res_trafo["pl_mw"].to_numpy()
                for pos in range(len(pl_tr)):
                    pl = float(pl_tr[pos])
                    if not math.isfinite(pl):
                        continue
                    zh = str(trafo_zone_hv[pos])
                    zl = str(trafo_zone_lv[pos])
                    if zh == zl:
                        z_loss_hat[zh] += pl
                    else:
                        z_loss_hat[zh] += 0.5 * pl
                        z_loss_hat[zl] += 0.5 * pl

            for z, l_obs in snap.zone_reported_loss_mw.items():
                l_hat = z_loss_hat.get(z, 0.0)
                r_val = cfg.w_loss * (l_hat - l_obs) / loss_scale
                if not math.isfinite(r_val):
                    r_val = 25.0
                res_list.append(r_val)
                z_res_acc.setdefault(z, []).append(abs(r_val))

        # L2 prior regularization keeps unidentifiable directions anchored to engineering priors.
        reg_scale = math.sqrt(cfg.w_reg)
        for val in theta:
            res_list.append(reg_scale * float(val))

        last_zone_res = z_res_acc
        return np.asarray(res_list, dtype=float)

    def _jac(theta: np.ndarray) -> np.ndarray:
        r_base = _residuals(theta)
        h = 0.025
        jac_mat = np.zeros((len(r_base), len(theta)), dtype=float)
        for k in range(len(theta)):
            tp = theta.copy()
            if theta[k] + h <= ub[k]:
                step_k = h
            else:
                step_k = -h
            tp[k] = theta[k] + step_k
            r_pert = _residuals(tp)
            jac_mat[:, k] = (r_pert - r_base) / step_k
        return jac_mat

    r0 = _residuals(x0)
    init_cost = 0.5 * float(np.sum(r0 * r0))

    opt = least_squares(
        _residuals,
        x0,
        jac=_jac,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=cfg.loss_huber_scale,
        x_scale="jac",
        max_nfev=cfg.max_nfev,
    )

    best_theta = np.clip(opt.x, lb, ub)
    rf = _residuals(best_theta)
    final_cost = 0.5 * float(np.sum(rf * rf))
    # Never return a worse point than initial x0.
    if final_cost > init_cost:
        best_theta = x0
        rf = _residuals(best_theta)
        final_cost = init_cost
    cost_red_pct = ((init_cost - final_cost) / max(init_cost, 1e-9)) * 100.0

    # Write calibrated parameters back to a fresh GridModel clone.
    cal_grid = work_grid.clone()
    r_m_opt, x_m_opt = _unpack_line_multipliers(best_theta)
    lp_opt, lq_opt = _unpack_load_arrays(best_theta)

    for ln in cal_grid.lines:
        if ln.line_id in line_pos:
            pos = line_pos[ln.line_id]
            ln.r_ohm_per_km = max(0.0, float(ln.r_ohm_per_km * r_m_opt[pos]))
            ln.x_ohm_per_km = float(ln.x_ohm_per_km * x_m_opt[pos])
            if ln.line_id in free_line_ids or bus_map[ln.from_bus].zone in overflow_zones:
                ln.r_uncertainty_rel = min(ln.r_uncertainty_rel, 0.12)
                ln.x_uncertainty_rel = min(ln.x_uncertainty_rel, 0.12)

    for ld in cal_grid.loads:
        if ld.load_id in load_pos:
            pos = load_pos[ld.load_id]
            ld.p_mw = float(lp_opt[pos])
            ld.q_mvar = float(lq_opt[pos])

    zone_stats = {
        z: float(np.mean(vals)) if vals else 0.0 for z, vals in last_zone_res.items()
    }

    return CalibrationResult(
        calibrated_grid=cal_grid,
        initial_cost=init_cost,
        final_cost=final_cost,
        cost_reduction_pct=float(cost_red_pct),
        n_fev=int(opt.nfev),
        success=bool(opt.success or final_cost < init_cost),
        cal_steps_used=[s.step_index for s in cal_snaps],
        zone_residual_stats=zone_stats,
    )
