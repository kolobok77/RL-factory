"""Tests for AC power flow conservation, loss breakdown, DLR, and N-1 security."""

from __future__ import annotations

import pytest

from grid_factory.core.schema import LineSpec
from grid_factory.physics import compute_dc_ptdf_lodf, run_ac_power_flow, run_n1_analysis
from grid_factory.twin_lab import load_ieee_benchmark


@pytest.mark.parametrize("case_name", ["ieee14", "ieee39", "ieee118"])
def test_ac_power_flow_conservation_and_losses(case_name: str) -> None:
    grid = load_ieee_benchmark(case_name, n_zones=3, seed=42)
    res = run_ac_power_flow(grid)
    assert res.converged
    assert abs(res.power_balance_mismatch_mw) < 1e-4
    assert res.total_loss_p_mw > 0.0
    assert abs(sum(res.zone_loss_p_mw.values()) - res.total_loss_p_mw) < 1e-4
    assert abs((res.trafo_core_loss_p_mw + res.trafo_load_loss_p_mw) - sum(res.trafo_loss_p_mw.values())) < 1e-5


def test_dlr_affects_losses_physically() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=2, seed=42)
    cold = run_ac_power_flow(grid, ambient_temp_c=0.0, wind_speed_ms=5.0)
    hot = run_ac_power_flow(grid, ambient_temp_c=38.0, wind_speed_ms=0.8)
    assert cold.converged and hot.converged
    assert hot.total_loss_p_mw > cold.total_loss_p_mw


def test_n1_parallel_line_not_marked_as_bridge() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=2, seed=42)
    # Find a true radial/bridge line if any, or duplicate an existing line as parallel circuit.
    n1_base = run_n1_analysis(grid)
    assert n1_base.base_converged
    # Duplicate line 0 as parallel single-entry line; removing either must NOT island.
    ref_line = grid.lines[0]
    new_id = max(ln.line_id for ln in grid.lines) + 1
    grid.lines.append(
        LineSpec(
            line_id=new_id,
            name="Parallel_Dup",
            from_bus=ref_line.from_bus,
            to_bus=ref_line.to_bus,
            length_km=ref_line.length_km,
            r_ohm_per_km=ref_line.r_ohm_per_km,
            x_ohm_per_km=ref_line.x_ohm_per_km,
            c_nf_per_km=ref_line.c_nf_per_km,
            max_i_ka=ref_line.max_i_ka,
        )
    )
    n1_dup = run_n1_analysis(grid)
    dup_case = next(c for c in n1_dup.all_cases if c.branch_key == f"line:{new_id}")
    ref_case = next(c for c in n1_dup.all_cases if c.branch_key == f"line:{ref_line.line_id}")
    assert not dup_case.islanding
    assert not ref_case.islanding


def test_n1_bridge_detection_on_radial_extension() -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=2, seed=42)
    # IEEE 14 bus 7->8 (trafo) is a radial spur; ensure N-1 flags at least 1 islanding branch.
    n1 = run_n1_analysis(grid)
    assert n1.base_converged
    assert n1.n_islanding >= 1
    assert n1.n_screened_ac > 0


def test_lodf_screening_overlaps_full_ac_top_risks() -> None:
    grid = load_ieee_benchmark("ieee39", n_zones=3, seed=42)
    sf = compute_dc_ptdf_lodf(grid)
    assert sf.ptdf.shape[0] == len(sf.branch_keys)
    assert sf.lodf.shape == (len(sf.branch_keys), len(sf.branch_keys))

    full_n1 = run_n1_analysis(grid, top_k_ac=None)
    screened_n1 = run_n1_analysis(grid, top_k_ac=15)
    assert full_n1.base_converged and screened_n1.base_converged
    top_full = {c.branch_key for c in full_n1.all_cases if not c.islanding}
    top_full_ranked = [c.branch_key for c in full_n1.all_cases if not c.islanding][:5]
    top_screened = {c.branch_key for c in screened_n1.all_cases if not c.islanding}
    assert len(set(top_full_ranked) & top_screened) >= 3
