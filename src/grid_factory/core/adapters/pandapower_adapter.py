"""Bidirectional adapter between Canonical Grid IR and pandapower."""

from __future__ import annotations

import copy
import functools
import importlib.util
import math
import os
from typing import Any

import numpy as np
import pandapower as pp
import pandas as pd

from grid_factory.core.priors import FUEL_DYNAMIC_PRIORS
from grid_factory.core.schema import (
    BusSpec,
    GeneratorSpec,
    GridModel,
    LineSpec,
    LoadSpec,
    Provenance,
    ShuntSpec,
    StaticGenSpec,
    TransformerSpec,
)


@functools.lru_cache(maxsize=1)
def use_numba() -> bool:
    """Return True if numba is installed and not disabled via GRID_FACTORY_NUMBA=0."""
    env = os.environ.get("GRID_FACTORY_NUMBA", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return False
    return importlib.util.find_spec("numba") is not None


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def _opt_float(val: Any) -> float | None:
    if _is_missing(val):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _float_or(val: Any, default: float) -> float:
    f = _opt_float(val)
    return default if f is None else f


def _str_or(val: Any, default: str = "") -> str:
    if _is_missing(val):
        return default
    return str(val)


def _extract_poly_costs(net: pp.pandapowerNet) -> dict[tuple[str, int], tuple[float, float, float]]:
    costs: dict[tuple[str, int], tuple[float, float, float]] = {}
    if not hasattr(net, "poly_cost") or len(net.poly_cost) == 0:
        return costs
    for _, row in net.poly_cost.iterrows():
        et = str(row["et"])
        elem = int(row["element"])
        c0 = _float_or(row.get("cp0_eur"), 0.0)
        c1 = _float_or(row.get("cp1_eur_per_mw"), 0.0)
        c2 = _float_or(row.get("cp2_eur_per_mw2"), 0.0)
        costs[(et, elem)] = (c2, c1, c0)
    return costs


def _parse_bus_type(raw_type: Any, bus_id: int, slack_buses: set[int], pv_buses: set[int]) -> str:
    if bus_id in slack_buses:
        return "slack"
    if bus_id in pv_buses:
        return "pv"
    s = _str_or(raw_type, "pq").lower()
    if s in ("slack", "ref", "b"):
        return "pq"
    return "pq"


def from_pandapower(
    net: pp.pandapowerNet,
    name: str | None = None,
    f_hz: float | None = None,
) -> GridModel:
    """Convert a pandapower network into a Canonical GridModel preserving element indices."""
    grid_name = name or _str_or(getattr(net, "name", None), "") or "grid"
    freq_hz = float(f_hz if f_hz is not None else _float_or(getattr(net, "f_hz", 50.0), 50.0))
    sn_mva = float(_float_or(getattr(net, "sn_mva", 100.0), 100.0))
    poly_costs = _extract_poly_costs(net)

    slack_buses: set[int] = set()
    if len(net.ext_grid) > 0:
        for _, row in net.ext_grid.iterrows():
            if bool(row.get("in_service", True)):
                slack_buses.add(int(row["bus"]))
    pv_buses: set[int] = set()
    if len(net.gen) > 0:
        for _, row in net.gen.iterrows():
            if bool(row.get("in_service", True)):
                b = int(row["bus"])
                if bool(row.get("slack", False)):
                    slack_buses.add(b)
                else:
                    pv_buses.add(b)

    buses: list[BusSpec] = []
    for idx, row in net.bus.iterrows():
        bus_id = int(idx)
        zone_raw = row.get("zone")
        zone = f"Z{_str_or(zone_raw, '0')}" if not _is_missing(zone_raw) else "Z0"
        if zone.startswith("ZZ"):
            zone = zone[1:]
        v_min = _float_or(row.get("min_vm_pu"), 0.90)
        v_max = _float_or(row.get("max_vm_pu"), 1.10)
        if v_min >= v_max:
            v_min, v_max = 0.90, 1.10
        bus_type = _parse_bus_type(row.get("type"), bus_id, slack_buses, pv_buses)
        buses.append(
            BusSpec(
                bus_id=bus_id,
                name=_str_or(row.get("name"), f"Bus_{bus_id}"),
                vn_kv=max(_float_or(row.get("vn_kv"), 110.0), 1e-3),
                zone=zone,
                bus_type=bus_type,  # type: ignore[arg-type]
                v_min_pu=v_min,
                v_max_pu=v_max,
                provenance=Provenance.OBSERVED,
            )
        )

    lines: list[LineSpec] = []
    for idx, row in net.line.iterrows():
        line_id = int(idx)
        length_km = max(_float_or(row.get("length_km"), 1.0), 1e-6)
        max_i_ka = max(_float_or(row.get("max_i_ka"), 1.0), 1e-4)
        lines.append(
            LineSpec(
                line_id=line_id,
                name=_str_or(row.get("name"), f"Line_{line_id}"),
                from_bus=int(row["from_bus"]),
                to_bus=int(row["to_bus"]),
                length_km=length_km,
                r_ohm_per_km=max(_float_or(row.get("r_ohm_per_km"), 0.0), 0.0),
                x_ohm_per_km=_float_or(row.get("x_ohm_per_km"), 0.1),
                c_nf_per_km=max(_float_or(row.get("c_nf_per_km"), 0.0), 0.0),
                g_us_per_km=max(_float_or(row.get("g_us_per_km"), 0.0), 0.0),
                max_i_ka=max_i_ka,
                df=max(_float_or(row.get("df"), 1.0), 1e-3),
                parallel=max(int(_float_or(row.get("parallel"), 1.0)), 1),
                in_service=bool(row.get("in_service", True)),
                provenance=Provenance.OBSERVED,
            )
        )

    transformers: list[TransformerSpec] = []
    for idx, row in net.trafo.iterrows():
        trafo_id = int(idx)
        tap_pos = _opt_float(row.get("tap_pos"))
        tap_neutral = _opt_float(row.get("tap_neutral"))
        tap_step_percent = _opt_float(row.get("tap_step_percent"))
        tap_step_degree = _opt_float(row.get("tap_step_degree"))
        raw_side = row.get("tap_side")
        tap_side: str | None = None
        if not _is_missing(raw_side):
            s = str(raw_side).lower()
            if s in ("hv", "lv"):
                tap_side = s
        raw_tct = row.get("tap_changer_type")
        tap_changer_type: str | None = None if _is_missing(raw_tct) else str(raw_tct)

        vk_pct = max(_float_or(row.get("vk_percent"), 10.0), 1e-4)
        vkr_pct = max(_float_or(row.get("vkr_percent"), 0.0), 0.0)
        if vkr_pct > vk_pct:
            vk_pct = vkr_pct

        transformers.append(
            TransformerSpec(
                trafo_id=trafo_id,
                name=_str_or(row.get("name"), f"Trafo_{trafo_id}"),
                hv_bus=int(row["hv_bus"]),
                lv_bus=int(row["lv_bus"]),
                sn_mva=max(_float_or(row.get("sn_mva"), sn_mva), 1e-3),
                vn_hv_kv=max(_float_or(row.get("vn_hv_kv"), 110.0), 1e-3),
                vn_lv_kv=max(_float_or(row.get("vn_lv_kv"), 10.0), 1e-3),
                vk_percent=vk_pct,
                vkr_percent=vkr_pct,
                pfe_kw=max(_float_or(row.get("pfe_kw"), 0.0), 0.0),
                i0_percent=_float_or(row.get("i0_percent"), 0.0),
                shift_degree=_float_or(row.get("shift_degree"), 0.0),
                tap_pos=tap_pos,
                tap_neutral=tap_neutral,
                tap_step_percent=tap_step_percent,
                tap_step_degree=tap_step_degree,
                tap_side=tap_side,  # type: ignore[arg-type]
                tap_changer_type=tap_changer_type,
                max_loading_percent=max(_float_or(row.get("max_loading_percent"), 100.0), 1.0),
                df=max(_float_or(row.get("df"), 1.0), 1e-3),
                parallel=max(int(_float_or(row.get("parallel"), 1.0)), 1),
                in_service=bool(row.get("in_service", True)),
                provenance=Provenance.OBSERVED,
            )
        )

    generators: list[GeneratorSpec] = []
    next_gen_id = 0
    h_def, d_def, r_def, xd_def = FUEL_DYNAMIC_PRIORS["thermal"]

    # Map ext_grid elements to slack generators (offset IDs cleanly so no collision with gen).
    gen_idx_list = [int(i) for i in net.gen.index]
    max_existing = max(gen_idx_list) if gen_idx_list else -1
    next_slack_id = max_existing + 1

    for idx, row in net.ext_grid.iterrows():
        eg_idx = int(idx)
        c2, c1, c0 = poly_costs.get(("ext_grid", eg_idx), (0.01, 20.0, 0.0))
        p_min = _float_or(row.get("min_p_mw"), 0.0)
        p_max = _float_or(row.get("max_p_mw"), 500.0)
        if p_max < p_min:
            p_max = p_min + 500.0
        q_min = _float_or(row.get("min_q_mvar"), -300.0)
        q_max = _float_or(row.get("max_q_mvar"), 300.0)
        if q_max < q_min:
            q_min, q_max = -300.0, 300.0
        p_init = 0.0
        if hasattr(net, "res_ext_grid") and len(net.res_ext_grid) > 0 and eg_idx in net.res_ext_grid.index:
            p_init = _float_or(net.res_ext_grid.loc[eg_idx, "p_mw"], 0.0)
        sn_est = max(abs(p_max), abs(p_min), abs(p_init), sn_mva)
        generators.append(
            GeneratorSpec(
                gen_id=next_slack_id,
                name=_str_or(row.get("name"), f"ExtGrid_{eg_idx}"),
                bus=int(row["bus"]),
                is_slack=True,
                p_mw=p_init,
                vm_pu=max(_float_or(row.get("vm_pu"), 1.0), 0.5),
                va_degree=_float_or(row.get("va_degree"), 0.0),
                p_min_mw=p_min,
                p_max_mw=p_max,
                q_min_mvar=q_min,
                q_max_mvar=q_max,
                sn_mva=sn_est,
                fuel_type="thermal",
                inertia_h_s=h_def,
                damping_d=d_def,
                droop_r=r_def,
                xd_prime_pu=xd_def,
                cost_c2=c2,
                cost_c1=c1,
                cost_c0=c0,
                in_service=bool(row.get("in_service", True)),
                provenance=Provenance.OBSERVED,
            )
        )
        next_slack_id += 1

    for idx, row in net.gen.iterrows():
        g_idx = int(idx)
        c2, c1, c0 = poly_costs.get(("gen", g_idx), (0.01, 20.0, 0.0))
        p_mw = _float_or(row.get("p_mw"), 0.0)
        p_min = _float_or(row.get("min_p_mw"), 0.0)
        p_max = _float_or(row.get("max_p_mw"), max(p_mw, 100.0))
        if p_max < p_min:
            p_max = max(p_min, p_mw)
        q_min = _float_or(row.get("min_q_mvar"), -200.0)
        q_max = _float_or(row.get("max_q_mvar"), 200.0)
        if q_max < q_min:
            q_min, q_max = -200.0, 200.0
        fuel_raw = _str_or(row.get("type"), "thermal").lower()
        fuel = fuel_raw if fuel_raw in FUEL_DYNAMIC_PRIORS else "thermal"
        h_s, d_pu, r_pu, xd_pu = FUEL_DYNAMIC_PRIORS[fuel]
        sn_gen = _float_or(row.get("sn_mva"), max(abs(p_max), abs(p_mw), sn_mva))
        if sn_gen <= 0.0:
            sn_gen = max(abs(p_max), abs(p_mw), sn_mva)
        generators.append(
            GeneratorSpec(
                gen_id=g_idx,
                name=_str_or(row.get("name"), f"Gen_{g_idx}"),
                bus=int(row["bus"]),
                is_slack=bool(row.get("slack", False)),
                p_mw=p_mw,
                vm_pu=max(_float_or(row.get("vm_pu"), 1.0), 0.5),
                va_degree=0.0,
                p_min_mw=p_min,
                p_max_mw=p_max,
                q_min_mvar=q_min,
                q_max_mvar=q_max,
                sn_mva=sn_gen,
                fuel_type=fuel,
                inertia_h_s=h_s,
                damping_d=d_pu,
                droop_r=r_pu,
                xd_prime_pu=xd_pu,
                cost_c2=c2,
                cost_c1=c1,
                cost_c0=c0,
                in_service=bool(row.get("in_service", True)),
                provenance=Provenance.OBSERVED,
            )
        )
        next_gen_id = max(next_gen_id, g_idx + 1)

    static_gens: list[StaticGenSpec] = []
    if len(net.sgen) > 0:
        for idx, row in net.sgen.iterrows():
            sg_idx = int(idx)
            c2, c1, c0 = poly_costs.get(("sgen", sg_idx), (0.0, 0.0, 0.0))
            p_mw = _float_or(row.get("p_mw"), 0.0)
            p_min = _float_or(row.get("min_p_mw"), 0.0)
            p_max = _float_or(row.get("max_p_mw"), max(p_mw, 0.0))
            static_gens.append(
                StaticGenSpec(
                    sgen_id=sg_idx,
                    name=_str_or(row.get("name"), f"SGen_{sg_idx}"),
                    bus=int(row["bus"]),
                    p_mw=p_mw,
                    q_mvar=_float_or(row.get("q_mvar"), 0.0),
                    p_min_mw=p_min,
                    p_max_mw=max(p_max, p_min),
                    q_min_mvar=_float_or(row.get("min_q_mvar"), -50.0),
                    q_max_mvar=_float_or(row.get("max_q_mvar"), 50.0),
                    fuel_type=_str_or(row.get("type"), "solar").lower() or "solar",
                    cost_c2=c2,
                    cost_c1=c1,
                    cost_c0=c0,
                    in_service=bool(row.get("in_service", True)),
                    provenance=Provenance.OBSERVED,
                )
            )

    loads: list[LoadSpec] = []
    for idx, row in net.load.iterrows():
        l_idx = int(idx)
        loads.append(
            LoadSpec(
                load_id=l_idx,
                name=_str_or(row.get("name"), f"Load_{l_idx}"),
                bus=int(row["bus"]),
                p_mw=_float_or(row.get("p_mw"), 0.0),
                q_mvar=_float_or(row.get("q_mvar"), 0.0),
                in_service=bool(row.get("in_service", True)),
                provenance=Provenance.OBSERVED,
            )
        )

    shunts: list[ShuntSpec] = []
    if len(net.shunt) > 0:
        for idx, row in net.shunt.iterrows():
            s_idx = int(idx)
            shunts.append(
                ShuntSpec(
                    shunt_id=s_idx,
                    name=_str_or(row.get("name"), f"Shunt_{s_idx}"),
                    bus=int(row["bus"]),
                    p_mw=_float_or(row.get("p_mw"), 0.0),
                    q_mvar=_float_or(row.get("q_mvar"), 0.0),
                    vn_kv=_opt_float(row.get("vn_kv")),
                    step=int(_float_or(row.get("step"), 1.0)),
                    in_service=bool(row.get("in_service", True)),
                    provenance=Provenance.OBSERVED,
                )
            )

    return GridModel(
        name=grid_name,
        f_hz=freq_hz,
        sn_mva=sn_mva,
        buses=buses,
        lines=lines,
        transformers=transformers,
        generators=generators,
        static_gens=static_gens,
        loads=loads,
        shunts=shunts,
        metadata={"source": "pandapower"},
    )


_EMPTY_NET_TEMPLATE: pp.pandapowerNet | None = None


def _clone_empty_net(name: str, f_hz: float, sn_mva: float) -> pp.pandapowerNet:
    global _EMPTY_NET_TEMPLATE
    if _EMPTY_NET_TEMPLATE is None:
        _EMPTY_NET_TEMPLATE = pp.create_empty_network()
    cloned = pp.pandapowerNet(
        {
            k: (v.copy(deep=True) if isinstance(v, pd.DataFrame) else copy.deepcopy(v))
            for k, v in _EMPTY_NET_TEMPLATE.items()
        }
    )
    cloned.name = name
    cloned.f_hz = f_hz
    cloned.sn_mva = sn_mva
    return cloned


def to_pandapower(grid: GridModel) -> pp.pandapowerNet:
    """Construct a pandapowerNet preserving explicit bus, branch, and element IDs."""
    net = _clone_empty_net(name=grid.name, f_hz=grid.f_hz, sn_mva=grid.sn_mva)
    bus_vn_map: dict[int, float] = {b.bus_id: b.vn_kv for b in grid.buses}

    if grid.buses:
        pp.create_buses(
            net,
            nr_buses=len(grid.buses),
            vn_kv=[b.vn_kv for b in grid.buses],
            index=[b.bus_id for b in grid.buses],
            name=[b.name for b in grid.buses],
            zone=[b.zone for b in grid.buses],
            min_vm_pu=[b.v_min_pu for b in grid.buses],
            max_vm_pu=[b.v_max_pu for b in grid.buses],
            type="b",
            in_service=True,
        )

    if grid.lines:
        pp.create_lines_from_parameters(
            net,
            from_buses=[ln.from_bus for ln in grid.lines],
            to_buses=[ln.to_bus for ln in grid.lines],
            length_km=[ln.length_km for ln in grid.lines],
            r_ohm_per_km=[ln.r_ohm_per_km for ln in grid.lines],
            x_ohm_per_km=[ln.x_ohm_per_km for ln in grid.lines],
            c_nf_per_km=[ln.c_nf_per_km for ln in grid.lines],
            g_us_per_km=[ln.g_us_per_km for ln in grid.lines],
            max_i_ka=[ln.max_i_ka for ln in grid.lines],
            name=[ln.name for ln in grid.lines],
            index=[ln.line_id for ln in grid.lines],
            df=[ln.df for ln in grid.lines],
            parallel=[ln.parallel for ln in grid.lines],
            in_service=[ln.in_service for ln in grid.lines],
        )

    if grid.transformers:
        tapped_trafos: list[TransformerSpec] = []
        plain_trafos: list[TransformerSpec] = []
        for tr in grid.transformers:
            has_tap = tr.tap_pos is not None or tr.tap_step_percent is not None or tr.tap_step_degree is not None
            if has_tap:
                tapped_trafos.append(tr)
            else:
                plain_trafos.append(tr)

        if plain_trafos:
            pp.create_transformers_from_parameters(
                net,
                hv_buses=[tr.hv_bus for tr in plain_trafos],
                lv_buses=[tr.lv_bus for tr in plain_trafos],
                sn_mva=[tr.sn_mva for tr in plain_trafos],
                vn_hv_kv=[tr.vn_hv_kv for tr in plain_trafos],
                vn_lv_kv=[tr.vn_lv_kv for tr in plain_trafos],
                vkr_percent=[tr.vkr_percent for tr in plain_trafos],
                vk_percent=[tr.vk_percent for tr in plain_trafos],
                pfe_kw=[tr.pfe_kw for tr in plain_trafos],
                i0_percent=[tr.i0_percent for tr in plain_trafos],
                shift_degree=[tr.shift_degree for tr in plain_trafos],
                max_loading_percent=[tr.max_loading_percent for tr in plain_trafos],
                df=[tr.df for tr in plain_trafos],
                parallel=[tr.parallel for tr in plain_trafos],
                name=[tr.name for tr in plain_trafos],
                index=[tr.trafo_id for tr in plain_trafos],
                in_service=[tr.in_service for tr in plain_trafos],
                tap_dependency_table=False,
            )

        if tapped_trafos:
            tap_changer_types: list[str | None] = []
            for tr in tapped_trafos:
                if tr.tap_changer_type is not None:
                    tap_changer_types.append(tr.tap_changer_type)
                elif tr.tap_step_percent is not None:
                    tap_changer_types.append("Ratio")
                elif tr.tap_step_degree is not None:
                    tap_changer_types.append("Symmetrical")
                else:
                    tap_changer_types.append(None)

            pp.create_transformers_from_parameters(
                net,
                hv_buses=[tr.hv_bus for tr in tapped_trafos],
                lv_buses=[tr.lv_bus for tr in tapped_trafos],
                sn_mva=[tr.sn_mva for tr in tapped_trafos],
                vn_hv_kv=[tr.vn_hv_kv for tr in tapped_trafos],
                vn_lv_kv=[tr.vn_lv_kv for tr in tapped_trafos],
                vkr_percent=[tr.vkr_percent for tr in tapped_trafos],
                vk_percent=[tr.vk_percent for tr in tapped_trafos],
                pfe_kw=[tr.pfe_kw for tr in tapped_trafos],
                i0_percent=[tr.i0_percent for tr in tapped_trafos],
                shift_degree=[tr.shift_degree for tr in tapped_trafos],
                tap_side=[tr.tap_side or "hv" for tr in tapped_trafos],
                tap_neutral=[0.0 if tr.tap_neutral is None else tr.tap_neutral for tr in tapped_trafos],
                tap_pos=[0.0 if tr.tap_pos is None else tr.tap_pos for tr in tapped_trafos],
                tap_step_percent=[math.nan if tr.tap_step_percent is None else tr.tap_step_percent for tr in tapped_trafos],
                tap_step_degree=[math.nan if tr.tap_step_degree is None else tr.tap_step_degree for tr in tapped_trafos],
                tap_changer_type=tap_changer_types,
                max_loading_percent=[tr.max_loading_percent for tr in tapped_trafos],
                df=[tr.df for tr in tapped_trafos],
                parallel=[tr.parallel for tr in tapped_trafos],
                name=[tr.name for tr in tapped_trafos],
                index=[tr.trafo_id for tr in tapped_trafos],
                in_service=[tr.in_service for tr in tapped_trafos],
                tap_dependency_table=False,
            )

    # Ensure at least one ext_grid exists if any online generator is marked slack.
    cost_elements: list[int] = []
    cost_ets: list[str] = []
    cost_c0: list[float] = []
    cost_c1: list[float] = []
    cost_c2: list[float] = []

    has_ext_grid = False
    eg_idx = 0
    pv_gens: list[GeneratorSpec] = []
    for gen in grid.generators:
        if gen.is_slack and not has_ext_grid and gen.in_service:
            pp.create_ext_grid(
                net,
                bus=gen.bus,
                vm_pu=gen.vm_pu,
                va_degree=gen.va_degree,
                name=gen.name,
                index=eg_idx,
                min_p_mw=gen.p_min_mw,
                max_p_mw=gen.p_max_mw,
                min_q_mvar=gen.q_min_mvar,
                max_q_mvar=gen.q_max_mvar,
                in_service=gen.in_service,
            )
            cost_elements.append(eg_idx)
            cost_ets.append("ext_grid")
            cost_c0.append(gen.cost_c0)
            cost_c1.append(gen.cost_c1)
            cost_c2.append(gen.cost_c2)
            has_ext_grid = True
            eg_idx += 1
        else:
            pv_gens.append(gen)

    if pv_gens:
        pp.create_gens(
            net,
            buses=[g.bus for g in pv_gens],
            p_mw=[g.p_mw for g in pv_gens],
            vm_pu=[g.vm_pu for g in pv_gens],
            sn_mva=[g.sn_mva for g in pv_gens],
            name=[g.name for g in pv_gens],
            index=[g.gen_id for g in pv_gens],
            min_p_mw=[g.p_min_mw for g in pv_gens],
            max_p_mw=[g.p_max_mw for g in pv_gens],
            min_q_mvar=[g.q_min_mvar for g in pv_gens],
            max_q_mvar=[g.q_max_mvar for g in pv_gens],
            slack=[g.is_slack for g in pv_gens],
            type=[g.fuel_type for g in pv_gens],
            controllable=True,
            in_service=[g.in_service for g in pv_gens],
        )
        for g in pv_gens:
            cost_elements.append(g.gen_id)
            cost_ets.append("gen")
            cost_c0.append(g.cost_c0)
            cost_c1.append(g.cost_c1)
            cost_c2.append(g.cost_c2)

    # Fallback: if no generator was marked slack, promote the largest online generator or first bus.
    if not has_ext_grid and len(grid.buses) > 0:
        slack_bus = grid.buses[0].bus_id
        if grid.generators:
            slack_bus = max(grid.generators, key=lambda g: g.p_max_mw).bus
        pp.create_ext_grid(net, bus=slack_bus, vm_pu=1.0, va_degree=0.0, name="AutoSlack", index=eg_idx)
        cost_elements.append(eg_idx)
        cost_ets.append("ext_grid")
        cost_c0.append(0.0)
        cost_c1.append(20.0)
        cost_c2.append(0.01)

    if grid.static_gens:
        pp.create_sgens(
            net,
            buses=[sg.bus for sg in grid.static_gens],
            p_mw=[sg.p_mw for sg in grid.static_gens],
            q_mvar=[sg.q_mvar for sg in grid.static_gens],
            name=[sg.name for sg in grid.static_gens],
            index=[sg.sgen_id for sg in grid.static_gens],
            min_p_mw=[sg.p_min_mw for sg in grid.static_gens],
            max_p_mw=[sg.p_max_mw for sg in grid.static_gens],
            min_q_mvar=[sg.q_min_mvar for sg in grid.static_gens],
            max_q_mvar=[sg.q_max_mvar for sg in grid.static_gens],
            type=[sg.fuel_type for sg in grid.static_gens],
            controllable=True,
            in_service=[sg.in_service for sg in grid.static_gens],
        )
        for sg in grid.static_gens:
            cost_elements.append(sg.sgen_id)
            cost_ets.append("sgen")
            cost_c0.append(sg.cost_c0)
            cost_c1.append(sg.cost_c1)
            cost_c2.append(sg.cost_c2)

    if cost_elements:
        pp.create_poly_costs(
            net,
            elements=cost_elements,
            et=cost_ets,
            cp1_eur_per_mw=cost_c1,
            cp2_eur_per_mw2=cost_c2,
            cp0_eur=cost_c0,
            check=False,
        )

    if grid.loads:
        pp.create_loads(
            net,
            buses=[ld.bus for ld in grid.loads],
            p_mw=[ld.p_mw for ld in grid.loads],
            q_mvar=[ld.q_mvar for ld in grid.loads],
            name=[ld.name for ld in grid.loads],
            index=[ld.load_id for ld in grid.loads],
            in_service=[ld.in_service for ld in grid.loads],
        )

    if grid.shunts:
        pp.create_shunts(
            net,
            buses=[sh.bus for sh in grid.shunts],
            q_mvar=[sh.q_mvar for sh in grid.shunts],
            p_mw=[sh.p_mw for sh in grid.shunts],
            vn_kv=[
                sh.vn_kv if (sh.vn_kv is not None and math.isfinite(sh.vn_kv)) else bus_vn_map[sh.bus]
                for sh in grid.shunts
            ],
            step=[sh.step for sh in grid.shunts],
            name=[sh.name for sh in grid.shunts],
            index=[sh.shunt_id for sh in grid.shunts],
            in_service=[sh.in_service for sh in grid.shunts],
        )

    return net
