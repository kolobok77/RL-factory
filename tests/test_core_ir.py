"""Tests for Canonical Grid IR, priors, DLR physics, and pandapower round-trip fidelity."""

from __future__ import annotations

import numpy as np
import pandapower as pp
import pandapower.networks as pn
import pytest

from grid_factory.core import (
    GridModel,
    compute_dlr_adjustments,
    nearest_voltage_prior,
)
from grid_factory.core.adapters import from_pandapower, to_pandapower, use_numba


@pytest.mark.parametrize("case_fn", [pn.case14, pn.case39, pn.case118])
def test_pandapower_round_trip_exact(case_fn) -> None:
    orig = case_fn()
    pp.runpp(orig, numba=use_numba())

    grid = from_pandapower(orig, name=case_fn.__name__)
    rebuilt = to_pandapower(grid)
    pp.runpp(rebuilt, numba=use_numba())

    vm_orig = orig.res_bus["vm_pu"].sort_index().to_numpy()
    vm_rt = rebuilt.res_bus["vm_pu"].sort_index().to_numpy()
    va_orig = orig.res_bus["va_degree"].sort_index().to_numpy()
    va_rt = rebuilt.res_bus["va_degree"].sort_index().to_numpy()

    assert np.max(np.abs(vm_orig - vm_rt)) < 1e-5
    assert np.max(np.abs(va_orig - va_rt)) < 1e-4

    pl_orig = float(orig.res_line["pl_mw"].sum() + orig.res_trafo["pl_mw"].sum())
    pl_rt = float(rebuilt.res_line["pl_mw"].sum() + rebuilt.res_trafo["pl_mw"].sum())
    assert abs(pl_orig - pl_rt) < 1e-4


def test_grid_model_json_round_trip() -> None:
    orig = pn.case14()
    grid = from_pandapower(orig, name="ieee14_json")
    raw = grid.model_dump_json()
    restored = GridModel.model_validate_json(raw)
    assert restored.name == "ieee14_json"
    assert len(restored.buses) == len(grid.buses)
    assert len(restored.lines) == len(grid.lines)
    assert len(restored.transformers) == len(grid.transformers)
    assert restored.zones() == grid.zones()
    mg = restored.to_networkx(multigraph=True)
    assert mg.number_of_nodes() == 14


def test_voltage_priors_and_dlr_monotonicity() -> None:
    p110 = nearest_voltage_prior(115.0)
    assert p110.vn_kv == 110.0
    p220 = nearest_voltage_prior(222.0)
    assert p220.vn_kv == 220.0
    assert p220.r_ohm_per_km < p110.r_ohm_per_km

    # Hot weather increases resistance and lowers ampacity.
    r_cold, i_cold = compute_dlr_adjustments(0.10, 0.80, ambient_temp_c=5.0, wind_speed_ms=2.0)
    r_hot, i_hot = compute_dlr_adjustments(0.10, 0.80, ambient_temp_c=35.0, wind_speed_ms=2.0)
    assert r_hot > r_cold
    assert i_hot < i_cold

    # Higher wind lowers resistance and increases ampacity.
    r_calm, i_calm = compute_dlr_adjustments(0.10, 0.80, ambient_temp_c=25.0, wind_speed_ms=0.8)
    r_windy, i_windy = compute_dlr_adjustments(0.10, 0.80, ambient_temp_c=25.0, wind_speed_ms=6.0)
    assert r_windy < r_calm
    assert i_windy > i_calm
