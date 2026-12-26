"""Tests for Jacobian stability, L-index, FVSI, PV continuation curve, and QV curve."""

from __future__ import annotations

from grid_factory.physics import (
    compute_jacobian_stability,
    compute_pv_curve,
    compute_qv_curve,
    compute_voltage_stability_indices,
    run_ac_power_flow,
)
from grid_factory.twin_lab import load_ieee_benchmark


def test_jacobian_and_indices_ieee14_ieee39() -> None:
    for case in ("ieee14", "ieee39"):
        grid = load_ieee_benchmark(case, n_zones=3, seed=42)
        jac = compute_jacobian_stability(grid)
        assert jac.converged
        assert jac.sigma_min_jacobian > 0.0
        assert jac.min_eig_reduced_q_jac > 0.0
        assert len(jac.weakest_buses) >= 1

        idx = compute_voltage_stability_indices(grid)
        assert idx.converged
        assert 0.0 <= idx.max_l_index < 1.0
        assert idx.max_fvsi >= 0.0


def test_pv_curve_nose_point_bracketed() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=2, seed=42)
    pv = compute_pv_curve(grid, max_lambda=5.0, step_init=0.15, min_step=0.01)
    assert pv.converged
    assert pv.lambda_max > 1.2
    assert pv.loadability_margin_mw > 0.0
    assert pv.critical_bus is not None

    # Verify point safely below nose converges.
    g_low = grid.clone()
    lam_low = 0.92 * pv.lambda_max
    for ld in g_low.loads:
        ld.p_mw *= lam_low
        ld.q_mvar *= lam_low
    for g in g_low.generators:
        if not g.is_slack:
            g.p_mw *= lam_low
    pf_low = run_ac_power_flow(g_low)
    assert pf_low.converged

    # Verify point well beyond nose diverges (unless clipped at max_lambda).
    if pv.lambda_max < 4.9:
        g_high = grid.clone()
        lam_high = 1.18 * pv.lambda_max
        for ld in g_high.loads:
            ld.p_mw *= lam_high
            ld.q_mvar *= lam_high
        for g in g_high.generators:
            if not g.is_slack:
                g.p_mw *= lam_high
        pf_high = run_ac_power_flow(g_high)
        assert not pf_high.converged


def test_qv_curve_margin_shrinks_under_reactive_load() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=2, seed=42)
    # Use a weak PQ load bus (bus 13 in 0-indexed IEEE 14).
    pq_bus = next(b.bus_id for b in reversed(grid.buses) if b.bus_type == "pq")
    qv_base = compute_qv_curve(grid, bus_id=pq_bus)
    assert qv_base.converged
    assert qv_base.q_margin_mvar > 0.0
    assert qv_base.v_critical_pu < 1.0

    # Add inductive reactive load at the same bus; margin must shrink.
    g_stressed = grid.clone()
    matched = False
    for ld in g_stressed.loads:
        if ld.bus == pq_bus:
            ld.q_mvar += 15.0
            matched = True
            break
    if not matched:
        from grid_factory.core.schema import LoadSpec

        g_stressed.loads.append(LoadSpec(load_id=999, bus=pq_bus, p_mw=0.0, q_mvar=15.0))

    qv_stressed = compute_qv_curve(g_stressed, bus_id=pq_bus)
    assert qv_stressed.converged
    assert qv_stressed.q_margin_mvar < qv_base.q_margin_mvar
