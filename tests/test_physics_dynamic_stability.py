"""Tests for SFR frequency response, Kron-reduced transient stability, CCT, and small-signal analysis."""

from __future__ import annotations

import math

from grid_factory.physics import analyze_frequency_stability, analyze_transient_stability
from grid_factory.twin_lab import load_ieee_benchmark


def test_frequency_stability_ieee39() -> None:
    grid = load_ieee_benchmark("ieee39", n_zones=3, seed=42)
    f1 = analyze_frequency_stability(grid, contingency_p_loss_mw=400.0)
    f2 = analyze_frequency_stability(grid, contingency_p_loss_mw=800.0)

    assert f1.converged and f2.converged
    assert 2.0 <= f1.system_inertia_h_s <= 9.0
    assert f1.rocof_hz_per_s < 0.0
    assert math.isclose(f2.rocof_hz_per_s, 2.0 * f1.rocof_hz_per_s, rel_tol=1e-6)
    assert f1.freq_nadir_hz < grid.f_hz
    assert f2.freq_nadir_hz < f1.freq_nadir_hz
    assert f1.t_nadir_s > 0.0


def test_transient_stability_and_cct_ieee39() -> None:
    grid = load_ieee_benchmark("ieee39", n_zones=3, seed=42)
    tr_short = analyze_transient_stability(grid, clearing_time_s=0.04, t_end_s=2.5, compute_cct=True)
    assert tr_short.converged
    assert tr_short.stable
    assert tr_short.small_signal.computed
    assert math.isfinite(tr_short.small_signal.min_damping_ratio)
    assert tr_short.small_signal.dominant_mode_hz > 0.0

    tr_long = analyze_transient_stability(
        grid, fault_bus=tr_short.fault_bus, clearing_time_s=0.60, t_end_s=2.5, compute_cct=False
    )
    assert tr_long.converged
    assert not tr_long.stable
    assert tr_short.cct_s is not None
    assert 0.04 < tr_short.cct_s < 0.60
