"""Tests for DC/AC OPF, loss sensitivity factors, and anomalous loss decomposition."""

from __future__ import annotations

import math

import numpy as np
import pytest

from grid_factory.physics import (
    compute_loss_sensitivity_factors,
    detect_anomalous_losses,
    run_ac_power_flow,
    run_opf_analysis,
)
from grid_factory.twin_lab import load_ieee_benchmark


@pytest.mark.parametrize("case_name", ["ieee14", "ieee39"])
def test_dc_and_ac_opf_convergence(case_name: str) -> None:
    grid = load_ieee_benchmark(case_name, n_zones=3, seed=42)
    dc_res = run_opf_analysis(grid, mode="dc", objective="cost", compute_lsf=False)
    assert dc_res.converged
    assert dc_res.total_cost > 0.0

    ac_res = run_opf_analysis(grid, mode="ac", objective="min_loss", compute_lsf=False)
    assert ac_res.converged
    assert ac_res.opf_loss_p_mw <= ac_res.base_loss_p_mw + 1e-2


def test_loss_sensitivity_factors_match_finite_difference() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=2, seed=42)
    lsf = compute_loss_sensitivity_factors(grid, delta_p_mw=1.0)
    assert len(lsf) == len(grid.buses)

    # Cross-check a load bus against an independent AC PF perturbation.
    target_bus = grid.loads[-1].bus
    base_loss = run_ac_power_flow(grid).total_loss_p_mw
    g_pert = grid.clone()
    g_pert.loads[-1].p_mw += 0.5
    pert_loss = run_ac_power_flow(g_pert).total_loss_p_mw
    fd_val = (pert_loss - base_loss) / 0.5
    assert math.isclose(lsf[target_bus], fd_val, rel_tol=0.05, abs_tol=1e-3)


def test_anomalous_loss_detector_separates_ntl_and_miscalibration() -> None:
    rng = np.random.default_rng(7)
    n = 24
    load_curve = 100.0 + 45.0 * np.sin(np.linspace(0, 2 * np.pi, n)) + rng.normal(0, 3.0, n)

    # Z0: normal (only small measurement noise)
    z0_tech = 0.0002 * load_curve**2
    z0_rep = z0_tech + rng.normal(0, 0.20, n)

    # Z1: non-technical loss (constant + linear theft/unmetered load)
    z1_tech = 0.0002 * load_curve**2
    z1_rep = z1_tech + 3.5 + 0.015 * load_curve + rng.normal(0, 0.20, n)

    # Z2: impedance miscalibration (pure quadratic excess ~ I^2 * dR)
    z2_tech = 0.0002 * load_curve**2
    z2_rep = z2_tech + 0.00018 * load_curve**2 + rng.normal(0, 0.15, n)

    report = detect_anomalous_losses(
        predicted_zone_tech_loss_mw={"Z0": z0_tech.tolist(), "Z1": z1_tech.tolist(), "Z2": z2_tech.tolist()},
        reported_zone_loss_mw={"Z0": z0_rep.tolist(), "Z1": z1_rep.tolist(), "Z2": z2_rep.tolist()},
        zone_load_p_mw={"Z0": load_curve.tolist(), "Z1": load_curve.tolist(), "Z2": load_curve.tolist()},
    )

    by_zone = {r.zone: r.classification for r in report.zones}
    assert by_zone["Z0"] == "normal"
    assert by_zone["Z1"] == "non_technical_anomaly"
    assert by_zone["Z2"] == "impedance_miscalibration"
