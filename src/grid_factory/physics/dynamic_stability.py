"""Dynamic, frequency (SFR), transient (Kron-reduced swing + CCT), and small-signal stability."""

from __future__ import annotations

import math

import numpy as np
import scipy.integrate as spi
import scipy.linalg as sla
from pydantic import BaseModel, Field

from grid_factory.core.adapters import to_pandapower
from grid_factory.core.schema import GridModel
from grid_factory.physics.power_flow import _solve_pp_with_fallback


class FrequencyStabilityResult(BaseModel):
    converged: bool
    f_nom_hz: float = 50.0
    total_kinetic_energy_mws: float = 0.0
    system_inertia_h_s: float = 0.0
    zone_inertia_h_s: dict[str, float] = Field(default_factory=dict)
    disturbance_p_loss_mw: float = 0.0
    rocof_hz_per_s: float = 0.0
    freq_nadir_hz: float = 50.0
    t_nadir_s: float = 0.0
    steady_state_freq_hz: float = 50.0
    ufls_risk: bool = False
    t_s: list[float] = Field(default_factory=list)
    freq_hz: list[float] = Field(default_factory=list)


class SmallSignalResult(BaseModel):
    computed: bool
    min_damping_ratio: float = 0.0
    dominant_mode_hz: float = 0.0
    eigenvalues_real: list[float] = Field(default_factory=list)
    eigenvalues_imag: list[float] = Field(default_factory=list)


class TransientStabilityResult(BaseModel):
    converged: bool
    fault_bus: int | None = None
    clearing_time_s: float = 0.10
    stable: bool = True
    max_angle_spread_deg: float = 0.0
    cct_s: float | None = None
    t_s: list[float] = Field(default_factory=list)
    coi_angle_spread_deg: list[float] = Field(default_factory=list)
    small_signal: SmallSignalResult = Field(default_factory=lambda: SmallSignalResult(computed=False))


def analyze_frequency_stability(
    grid: GridModel,
    contingency_p_loss_mw: float | None = None,
    t_end_s: float = 30.0,
    ufls_threshold_hz: float | None = None,
) -> FrequencyStabilityResult:
    """Aggregate System Frequency Response (SFR) analysis for generator-loss contingency."""
    f0 = grid.f_hz
    ufls_lim = ufls_threshold_hz if ufls_threshold_hz is not None else (f0 - 0.8 if f0 <= 55.0 else f0 - 0.7)

    online_gens = [g for g in grid.generators if g.in_service]
    if not online_gens:
        return FrequencyStabilityResult(converged=False, f_nom_hz=f0)

    bus_map = grid.bus_map()
    e_kin_total = 0.0
    s_total = 0.0
    zone_ekin: dict[str, float] = {z: 0.0 for z in grid.zones()}
    zone_s: dict[str, float] = {z: 0.0 for z in grid.zones()}
    inv_droop_s = 0.0
    d_weighted = 0.0

    for g in online_gens:
        sn = max(g.sn_mva, g.p_max_mw, 1.0)
        ekin = g.inertia_h_s * sn
        e_kin_total += ekin
        s_total += sn
        z = bus_map[g.bus].zone if g.bus in bus_map else "Z0"
        zone_ekin[z] = zone_ekin.get(z, 0.0) + ekin
        zone_s[z] = zone_s.get(z, 0.0) + sn
        inv_droop_s += sn / max(g.droop_r, 0.01)
        d_weighted += g.damping_d * sn

    s_total = max(s_total, 1.0)
    h_sys = e_kin_total / s_total
    zone_h = {z: (zone_ekin[z] / zone_s[z] if zone_s[z] > 0 else 0.0) for z in grid.zones()}

    if contingency_p_loss_mw is None:
        # Use largest online generator dispatch (fallback to 10% of total load).
        p_load_tot = sum(ld.p_mw for ld in grid.loads if ld.in_service)
        max_gen_p = max((g.p_mw for g in online_gens if g.p_mw > 0), default=0.10 * p_load_tot)
        delta_p_mw = min(max(max_gen_p, 1.0), 0.35 * max(p_load_tot, max_gen_p, 1.0))
    else:
        delta_p_mw = float(contingency_p_loss_mw)

    if e_kin_total <= 1e-6:
        return FrequencyStabilityResult(converged=False, f_nom_hz=f0)

    rocof_hz_s = -f0 * delta_p_mw / (2.0 * e_kin_total)

    # Aggregate governor-turbine SFR ODE on system S_base = s_total:
    # 2 H d(dw)/dt = -dp_dist - D_sys * dw + dp_m
    # T_g d(x_g)/dt = -(1/R_eff) * dw - x_g
    # T_t d(dp_m)/dt = x_g - dp_m
    dp_pu = delta_p_mw / s_total
    d_sys = max(d_weighted / s_total, 0.5)
    r_inv_eff = max(inv_droop_s / s_total, 1.0)
    t_g = 0.25
    t_t = 0.55

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        dw, xg, dpm = float(y[0]), float(y[1]), float(y[2])
        d_dw = (-dp_pu - d_sys * dw + dpm) / max(2.0 * h_sys, 0.1)
        d_xg = (-r_inv_eff * dw - xg) / t_g
        d_dpm = (xg - dpm) / t_t
        return [d_dw, d_xg, d_dpm]

    t_eval = np.linspace(0.0, t_end_s, 151)
    sol = spi.solve_ivp(rhs, (0.0, t_end_s), [0.0, 0.0, 0.0], t_eval=t_eval, method="RK45", rtol=1e-7, atol=1e-9)
    if not sol.success:
        return FrequencyStabilityResult(converged=False, f_nom_hz=f0)

    freqs = f0 * (1.0 + sol.y[0])
    nadir_idx = int(np.argmin(freqs))
    nadir_hz = float(freqs[nadir_idx])
    t_nadir = float(sol.t[nadir_idx])
    ss_freq = float(f0 * (1.0 - dp_pu / (d_sys + r_inv_eff)))

    return FrequencyStabilityResult(
        converged=True,
        f_nom_hz=f0,
        total_kinetic_energy_mws=e_kin_total,
        system_inertia_h_s=h_sys,
        zone_inertia_h_s=zone_h,
        disturbance_p_loss_mw=delta_p_mw,
        rocof_hz_per_s=float(rocof_hz_s),
        freq_nadir_hz=nadir_hz,
        t_nadir_s=t_nadir,
        steady_state_freq_hz=ss_freq,
        ufls_risk=bool(nadir_hz < ufls_lim),
        t_s=[float(x) for x in sol.t],
        freq_hz=[float(x) for x in freqs],
    )


def _kron_reduce(y_aug: np.ndarray, keep_idx: np.ndarray) -> np.ndarray:
    n = y_aug.shape[0]
    mask = np.ones(n, dtype=bool)
    mask[keep_idx] = False
    elim_idx = np.where(mask)[0]
    if len(elim_idx) == 0:
        return y_aug[np.ix_(keep_idx, keep_idx)]
    y_gg = y_aug[np.ix_(keep_idx, keep_idx)]
    y_ge = y_aug[np.ix_(keep_idx, elim_idx)]
    y_eg = y_aug[np.ix_(elim_idx, keep_idx)]
    y_ee = y_aug[np.ix_(elim_idx, elim_idx)]
    try:
        return y_gg - y_ge @ np.linalg.solve(y_ee, y_eg)
    except np.linalg.LinAlgError:
        return y_gg - y_ge @ np.linalg.pinv(y_ee) @ y_eg


def _simulate_swing(
    y_fault: np.ndarray,
    y_post: np.ndarray,
    e_mag: np.ndarray,
    delta0: np.ndarray,
    pm0: np.ndarray,
    h_sys_base: np.ndarray,
    d_sys_base: np.ndarray,
    r_inv_sys_base: np.ndarray,
    w0: float,
    clearing_time_s: float,
    t_end_s: float,
    angle_instability_deg: float,
) -> tuple[bool, bool, float, np.ndarray, np.ndarray]:
    n_gen = len(e_mag)
    g_f, b_f = np.real(y_fault), np.imag(y_fault)
    g_p, b_p = np.real(y_post), np.imag(y_post)
    e_outer = np.outer(e_mag, e_mag)

    def _pe(delta: np.ndarray, g_mat: np.ndarray, b_mat: np.ndarray) -> np.ndarray:
        diff = delta[:, None] - delta[None, :]
        return np.sum(e_outer * (g_mat * np.cos(diff) + b_mat * np.sin(diff)), axis=1)

    def make_rhs(g_mat: np.ndarray, b_mat: np.ndarray):
        def rhs(_t: float, y: np.ndarray) -> np.ndarray:
            delta = y[:n_gen]
            dw = y[n_gen : 2 * n_gen]
            dpm = y[2 * n_gen :]
            pe = _pe(delta, g_mat, b_mat)
            d_delta = w0 * dw
            d_dw = (pm0 + dpm - pe - d_sys_base * dw) / np.maximum(2.0 * h_sys_base, 1e-3)
            # First-order primary governor response with tau = 0.5 s.
            d_dpm = (-r_inv_sys_base * dw - dpm) / 0.5
            return np.concatenate([d_delta, d_dw, d_dpm])

        return rhs

    y0 = np.concatenate([delta0, np.zeros(n_gen), np.zeros(n_gen)])
    sol1 = spi.solve_ivp(
        make_rhs(g_f, b_f),
        (0.0, clearing_time_s),
        y0,
        method="RK45",
        max_step=min(clearing_time_s / 4.0, 0.02),
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol1.success:
        return False, False, 180.0, np.array([0.0]), np.array([0.0])

    n_post_pts = 120
    t_eval_post = np.linspace(clearing_time_s, t_end_s, n_post_pts)
    sol2 = spi.solve_ivp(
        make_rhs(g_p, b_p),
        (clearing_time_s, t_end_s),
        sol1.y[:, -1],
        t_eval=t_eval_post,
        method="RK45",
        max_step=0.05,
        rtol=1e-6,
        atol=1e-8,
    )
    if not sol2.success:
        return False, False, 180.0, sol1.t, np.zeros_like(sol1.t)

    t_all = np.concatenate([sol1.t[:-1], sol2.t])
    deltas = np.concatenate([sol1.y[:n_gen, :-1], sol2.y[:n_gen, :]], axis=1)
    h_weights = h_sys_base / max(float(np.sum(h_sys_base)), 1e-6)
    coi = np.sum(h_weights[:, None] * deltas, axis=0)
    rel_deg = np.degrees(deltas - coi[None, :])
    spread_deg = np.max(rel_deg, axis=0) - np.min(rel_deg, axis=0)
    max_spread = float(np.max(spread_deg))
    stable = max_spread < angle_instability_deg
    return True, stable, max_spread, t_all, spread_deg


def _compute_small_signal(
    y_post: np.ndarray,
    e_mag: np.ndarray,
    delta_eq: np.ndarray,
    h_sys_base: np.ndarray,
    d_sys_base: np.ndarray,
    w0: float,
) -> SmallSignalResult:
    n_gen = len(e_mag)
    if n_gen < 2:
        return SmallSignalResult(computed=False)

    g_p, b_p = np.real(y_post), np.imag(y_post)
    e_outer = np.outer(e_mag, e_mag)
    diff = delta_eq[:, None] - delta_eq[None, :]
    k_off = e_outer * (g_p * np.sin(diff) - b_p * np.cos(diff))
    np.fill_diagonal(k_off, 0.0)
    k_mat = k_off.copy()
    np.fill_diagonal(k_mat, -np.sum(k_off, axis=1))

    # Linearized state matrix A for [d_delta, d_dw]
    inv_2h = 1.0 / np.maximum(2.0 * h_sys_base, 1e-3)
    a_mat = np.zeros((2 * n_gen, 2 * n_gen), dtype=float)
    a_mat[:n_gen, n_gen:] = w0 * np.eye(n_gen)
    a_mat[n_gen:, :n_gen] = -inv_2h[:, None] * k_mat
    a_mat[n_gen:, n_gen:] = -np.diag(d_sys_base * inv_2h)

    eigs = sla.eigvals(a_mat)
    # Filter oscillatory electromechanical modes (0.1 to 4.0 Hz).
    osc = [ev for ev in eigs if 0.1 * 2 * math.pi <= abs(ev.imag) <= 4.0 * 2 * math.pi and ev.imag > 0]
    if not osc:
        osc = [ev for ev in eigs if ev.imag > 1e-4]
    if not osc:
        return SmallSignalResult(
            computed=True,
            eigenvalues_real=[float(ev.real) for ev in eigs],
            eigenvalues_imag=[float(ev.imag) for ev in eigs],
        )

    ratios = [float(-ev.real / max(abs(ev), 1e-9)) for ev in osc]
    min_i = int(np.argmin(ratios))
    dom = osc[min_i]
    return SmallSignalResult(
        computed=True,
        min_damping_ratio=ratios[min_i],
        dominant_mode_hz=float(abs(dom.imag) / (2.0 * math.pi)),
        eigenvalues_real=[float(ev.real) for ev in eigs],
        eigenvalues_imag=[float(ev.imag) for ev in eigs],
    )


def analyze_transient_stability(
    grid: GridModel,
    fault_bus: int | None = None,
    clearing_time_s: float = 0.10,
    t_end_s: float = 3.0,
    compute_cct: bool = True,
    angle_instability_deg: float = 150.0,
) -> TransientStabilityResult:
    """Multi-machine Kron-reduced transient stability, CCT binary search, and small-signal analysis."""
    net = to_pandapower(grid)
    ok, _method, _err = _solve_pp_with_fallback(net, enforce_q_lims=False)
    if not ok or not hasattr(net, "_ppc") or "internal" not in net._ppc:
        return TransientStabilityResult(converged=False, clearing_time_s=clearing_time_s)

    internal = net._ppc["internal"]
    ybus = internal["Ybus"].toarray().astype(complex)
    v_bus = internal["V"].astype(complex)
    sn_base = grid.sn_mva
    n_bus = ybus.shape[0]
    lookup = net._pd2ppc_lookups["bus"]

    # Map online synchronous generators to their internal _ppc bus indices and dispatch.
    gen_records: list[tuple[int, complex, float, float, float, float, float]] = []
    # (ppc_bus, S_gen_pu, xd_prime_sys_pu, H_sys, D_sys, R_inv_sys)
    for g in grid.generators:
        if not g.in_service or g.bus >= len(lookup):
            continue
        ppc_b = int(lookup[g.bus])
        if ppc_b < 0 or ppc_b >= n_bus:
            continue
        # Match solved dispatch from ext_grid or gen table.
        p_mw = g.p_mw
        q_mvar = 0.0
        if g.is_slack and len(net.res_ext_grid) > 0:
            eg_rows = net.ext_grid[net.ext_grid["bus"] == g.bus]
            if len(eg_rows) > 0:
                eg_i = eg_rows.index[0]
                p_mw = float(net.res_ext_grid.loc[eg_i, "p_mw"])
                q_mvar = float(net.res_ext_grid.loc[eg_i, "q_mvar"])
        elif g.gen_id in net.res_gen.index:
            p_mw = float(net.res_gen.loc[g.gen_id, "p_mw"])
            q_mvar = float(net.res_gen.loc[g.gen_id, "q_mvar"])

        sn_g = max(g.sn_mva, g.p_max_mw, abs(p_mw), 1.0)
        xd_sys = max(g.xd_prime_pu * (sn_base / sn_g), 0.01)
        h_sys = max(g.inertia_h_s * (sn_g / sn_base), 0.05)
        d_sys = max(g.damping_d * (sn_g / sn_base), 0.05)
        r_inv_sys = (sn_g / sn_base) / max(g.droop_r, 0.01)
        gen_records.append((ppc_b, complex(p_mw, q_mvar) / sn_base, xd_sys, h_sys, d_sys, r_inv_sys, float(g.sn_mva)))

    if len(gen_records) < 2:
        return TransientStabilityResult(converged=False, clearing_time_s=clearing_time_s)

    n_gen = len(gen_records)
    # Add constant-admittance loads to Ybus diagonal.
    y_pre_net = ybus.copy()
    if len(net.load) > 0:
        for idx, row in net.load.iterrows():
            if not bool(row.get("in_service", True)):
                continue
            b = int(row["bus"])
            if b >= len(lookup):
                continue
            ppc_b = int(lookup[b])
            vm_sq = max(abs(v_bus[ppc_b]) ** 2, 0.04)
            s_load_pu = complex(float(row["p_mw"]), float(row["q_mvar"])) / sn_base
            y_pre_net[ppc_b, ppc_b] += np.conj(s_load_pu) / vm_sq

    # Augment Ybus with n_gen internal generator EMF nodes connected via y_d = 1/(j*xd').
    y_aug = np.zeros((n_bus + n_gen, n_bus + n_gen), dtype=complex)
    y_aug[:n_bus, :n_bus] = y_pre_net

    e_mag = np.zeros(n_gen, dtype=float)
    delta0 = np.zeros(n_gen, dtype=float)
    pm0 = np.zeros(n_gen, dtype=float)
    h_arr = np.zeros(n_gen, dtype=float)
    d_arr = np.zeros(n_gen, dtype=float)
    r_inv_arr = np.zeros(n_gen, dtype=float)

    for k, (ppc_b, s_gen_pu, xd_sys, h_sys, d_sys, r_inv_sys, _sn) in enumerate(gen_records):
        vt = v_bus[ppc_b]
        i_gen = np.conj(s_gen_pu / vt) if abs(vt) > 1e-6 else 0j
        e_int = vt + 1j * xd_sys * i_gen
        e_mag[k] = float(abs(e_int))
        delta0[k] = float(np.angle(e_int))
        pm0[k] = float(np.real(e_int * np.conj(i_gen)))
        h_arr[k] = h_sys
        d_arr[k] = d_sys
        r_inv_arr[k] = r_inv_sys

        y_d = 1.0 / (1j * xd_sys)
        int_node = n_bus + k
        y_aug[int_node, int_node] += y_d
        y_aug[ppc_b, ppc_b] += y_d
        y_aug[int_node, ppc_b] -= y_d
        y_aug[ppc_b, int_node] -= y_d

    # Select fault bus: default to largest-output generator terminal bus.
    if fault_bus is None or fault_bus >= len(lookup) or int(lookup[fault_bus]) < 0:
        largest_k = int(np.argmax(pm0))
        fault_ppc = gen_records[largest_k][0]
        chosen_fault_bus = next(
            (int(b) for b in net.bus.index if int(b) < len(lookup) and int(lookup[int(b)]) == fault_ppc),
            grid.buses[0].bus_id,
        )
    else:
        chosen_fault_bus = fault_bus
        fault_ppc = int(lookup[fault_bus])

    keep_gen = np.arange(n_bus, n_bus + n_gen)
    y_red_post = _kron_reduce(y_aug, keep_gen)

    # Bolted 3-phase fault at fault_ppc: large shunt admittance (1e6 pu) approximates V_fault = 0.
    y_aug_fault = y_aug.copy()
    y_aug_fault[fault_ppc, fault_ppc] += 1e6
    y_red_fault = _kron_reduce(y_aug_fault, keep_gen)

    # Enforce exact initial P_e(delta0) == P_m0 using reduced post-fault network.
    g_p, b_p = np.real(y_red_post), np.imag(y_red_post)
    diff0 = delta0[:, None] - delta0[None, :]
    pm0 = np.sum(np.outer(e_mag, e_mag) * (g_p * np.cos(diff0) + b_p * np.sin(diff0)), axis=1)

    w0 = 2.0 * math.pi * grid.f_hz
    ok_sim, stable, max_spread, t_all, spread_deg = _simulate_swing(
        y_fault=y_red_fault,
        y_post=y_red_post,
        e_mag=e_mag,
        delta0=delta0,
        pm0=pm0,
        h_sys_base=h_arr,
        d_sys_base=d_arr,
        r_inv_sys_base=r_inv_arr,
        w0=w0,
        clearing_time_s=clearing_time_s,
        t_end_s=t_end_s,
        angle_instability_deg=angle_instability_deg,
    )
    if not ok_sim:
        return TransientStabilityResult(
            converged=False, fault_bus=chosen_fault_bus, clearing_time_s=clearing_time_s
        )

    cct_val: float | None = None
    if compute_cct:
        lo, hi = 0.02, 0.80
        # Check endpoints first.
        _, st_lo, _, _, _ = _simulate_swing(
            y_red_fault, y_red_post, e_mag, delta0, pm0, h_arr, d_arr, r_inv_arr, w0, lo, min(t_end_s, 2.5), angle_instability_deg
        )
        _, st_hi, _, _, _ = _simulate_swing(
            y_red_fault, y_red_post, e_mag, delta0, pm0, h_arr, d_arr, r_inv_arr, w0, hi, min(t_end_s, 2.5), angle_instability_deg
        )
        if st_lo and not st_hi:
            for _ in range(9):
                mid = 0.5 * (lo + hi)
                ok_m, st_m, _, _, _ = _simulate_swing(
                    y_red_fault, y_red_post, e_mag, delta0, pm0, h_arr, d_arr, r_inv_arr, w0, mid, min(t_end_s, 2.5), angle_instability_deg
                )
                if ok_m and st_m:
                    lo = mid
                else:
                    hi = mid
            cct_val = float(0.5 * (lo + hi))
        elif st_hi:
            cct_val = hi
        else:
            cct_val = lo

    ss = _compute_small_signal(y_red_post, e_mag, delta0, h_arr, d_arr, w0)

    # Subsample trace lightly for compact JSON serialization.
    stride = max(len(t_all) // 120, 1)
    return TransientStabilityResult(
        converged=True,
        fault_bus=chosen_fault_bus,
        clearing_time_s=clearing_time_s,
        stable=stable,
        max_angle_spread_deg=max_spread,
        cct_s=cct_val,
        t_s=[float(x) for x in t_all[::stride]],
        coi_angle_spread_deg=[float(x) for x in spread_deg[::stride]],
        small_signal=ss,
    )
