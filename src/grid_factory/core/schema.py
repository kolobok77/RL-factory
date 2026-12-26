"""Canonical Grid IR (Pydantic v2 schemas) and observation bundles."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

import networkx as nx
from pydantic import BaseModel, ConfigDict, Field


class Provenance(str, Enum):
    """Data origin tag for every element in the canonical grid model."""

    OBSERVED = "observed"
    INFERRED = "inferred"
    SYNTHETIC = "synthetic"
    EQUIVALENT = "equivalent"


class BusSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bus_id: int
    name: str = ""
    vn_kv: float = Field(gt=0.0)
    zone: str = "Z0"
    bus_type: Literal["slack", "pv", "pq"] = "pq"
    v_min_pu: float = 0.90
    v_max_pu: float = 1.10
    lat: float | None = None
    lon: float | None = None
    x_coord: float | None = None
    y_coord: float | None = None
    provenance: Provenance = Provenance.OBSERVED


class LineSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    line_id: int
    name: str = ""
    from_bus: int
    to_bus: int
    length_km: float = Field(gt=0.0)
    r_ohm_per_km: float = Field(ge=0.0)
    x_ohm_per_km: float
    c_nf_per_km: float = Field(default=0.0, ge=0.0)
    g_us_per_km: float = Field(default=0.0, ge=0.0)
    max_i_ka: float = Field(gt=0.0)
    df: float = Field(default=1.0, gt=0.0)
    parallel: int = Field(default=1, ge=1)
    in_service: bool = True
    provenance: Provenance = Provenance.OBSERVED
    r_uncertainty_rel: float = Field(default=0.0, ge=0.0)
    x_uncertainty_rel: float = Field(default=0.0, ge=0.0)


class TransformerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trafo_id: int
    name: str = ""
    hv_bus: int
    lv_bus: int
    sn_mva: float = Field(gt=0.0)
    vn_hv_kv: float = Field(gt=0.0)
    vn_lv_kv: float = Field(gt=0.0)
    vk_percent: float = Field(gt=0.0)
    vkr_percent: float = Field(ge=0.0)
    pfe_kw: float = Field(default=0.0, ge=0.0)
    i0_percent: float = 0.0
    shift_degree: float = 0.0
    tap_pos: float | None = None
    tap_neutral: float | None = None
    tap_step_percent: float | None = None
    tap_step_degree: float | None = None
    tap_side: Literal["hv", "lv"] | None = None
    tap_changer_type: str | None = None
    max_loading_percent: float = Field(default=100.0, gt=0.0)
    df: float = Field(default=1.0, gt=0.0)
    parallel: int = Field(default=1, ge=1)
    in_service: bool = True
    provenance: Provenance = Provenance.OBSERVED


class GeneratorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gen_id: int
    name: str = ""
    bus: int
    is_slack: bool = False
    p_mw: float = 0.0
    vm_pu: float = Field(default=1.0, gt=0.0)
    va_degree: float = 0.0
    p_min_mw: float = 0.0
    p_max_mw: float = 100.0
    q_min_mvar: float = -100.0
    q_max_mvar: float = 100.0
    sn_mva: float = Field(default=100.0, gt=0.0)
    fuel_type: str = "thermal"
    inertia_h_s: float = Field(default=4.0, ge=0.0)
    damping_d: float = Field(default=1.5, ge=0.0)
    droop_r: float = Field(default=0.05, gt=0.0)
    xd_prime_pu: float = Field(default=0.25, gt=0.0)
    cost_c2: float = 0.01
    cost_c1: float = 20.0
    cost_c0: float = 0.0
    in_service: bool = True
    provenance: Provenance = Provenance.OBSERVED


class StaticGenSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sgen_id: int
    name: str = ""
    bus: int
    p_mw: float = 0.0
    q_mvar: float = 0.0
    p_min_mw: float = 0.0
    p_max_mw: float = 100.0
    q_min_mvar: float = -50.0
    q_max_mvar: float = 50.0
    fuel_type: str = "solar"
    cost_c2: float = 0.0
    cost_c1: float = 0.0
    cost_c0: float = 0.0
    in_service: bool = True
    provenance: Provenance = Provenance.OBSERVED


class LoadSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    load_id: int
    name: str = ""
    bus: int
    p_mw: float = 0.0
    q_mvar: float = 0.0
    in_service: bool = True
    provenance: Provenance = Provenance.OBSERVED


class ShuntSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shunt_id: int
    name: str = ""
    bus: int
    p_mw: float = 0.0
    q_mvar: float = 0.0
    vn_kv: float | None = None
    step: int = 1
    in_service: bool = True
    provenance: Provenance = Provenance.OBSERVED


class GridModel(BaseModel):
    """Unified, solver-independent representation of a power grid."""

    model_config = ConfigDict(extra="forbid")

    name: str = "grid"
    f_hz: float = Field(default=50.0, gt=0.0)
    sn_mva: float = Field(default=100.0, gt=0.0)
    buses: list[BusSpec] = Field(default_factory=list)
    lines: list[LineSpec] = Field(default_factory=list)
    transformers: list[TransformerSpec] = Field(default_factory=list)
    generators: list[GeneratorSpec] = Field(default_factory=list)
    static_gens: list[StaticGenSpec] = Field(default_factory=list)
    loads: list[LoadSpec] = Field(default_factory=list)
    shunts: list[ShuntSpec] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def clone(self) -> GridModel:
        """Return a deep copy of the model."""
        return self.model_copy(deep=True)

    def bus_map(self) -> dict[int, BusSpec]:
        """Return mapping from bus_id to BusSpec."""
        return {b.bus_id: b for b in self.buses}

    def zones(self) -> list[str]:
        """Return sorted unique zone identifiers."""
        return sorted({b.zone for b in self.buses})

    def to_networkx(
        self,
        include_out_of_service: bool = False,
        multigraph: bool = True,
    ) -> nx.MultiGraph | nx.Graph:
        """Build NetworkX topology graph over buses, lines, and transformers."""
        graph: nx.MultiGraph | nx.Graph = nx.MultiGraph() if multigraph else nx.Graph()
        for bus in self.buses:
            graph.add_node(
                bus.bus_id,
                vn_kv=bus.vn_kv,
                zone=bus.zone,
                bus_type=bus.bus_type,
                provenance=bus.provenance.value,
            )
        for line in self.lines:
            if not include_out_of_service and not line.in_service:
                continue
            graph.add_edge(
                line.from_bus,
                line.to_bus,
                key=f"line:{line.line_id}",
                branch_type="line",
                branch_id=line.line_id,
                parallel=line.parallel,
                provenance=line.provenance.value,
            )
        for trafo in self.transformers:
            if not include_out_of_service and not trafo.in_service:
                continue
            graph.add_edge(
                trafo.hv_bus,
                trafo.lv_bus,
                key=f"trafo:{trafo.trafo_id}",
                branch_type="trafo",
                branch_id=trafo.trafo_id,
                parallel=trafo.parallel,
                provenance=trafo.provenance.value,
            )
        return graph


class SnapshotObservation(BaseModel):
    """Publicly observable telemetry for a single timestamp."""

    model_config = ConfigDict(extra="forbid")

    step_index: int
    timestamp_label: str
    ambient_temp_c: float = 20.0
    wind_speed_ms: float = 2.0
    solar_irradiance_wm2: float = 0.0
    zone_load_p_mw: dict[str, float] = Field(default_factory=dict)
    zone_load_q_mvar: dict[str, float] = Field(default_factory=dict)
    zone_gen_p_mw: dict[str, float] = Field(default_factory=dict)
    observed_bus_vm_pu: dict[int, float] = Field(default_factory=dict)
    observed_line_p_from_mw: dict[int, float] = Field(default_factory=dict)
    observed_line_q_from_mvar: dict[int, float] = Field(default_factory=dict)
    zone_reported_loss_mw: dict[str, float] = Field(default_factory=dict)
    outaged_lines: list[int] = Field(default_factory=list)


class ObservationBundle(BaseModel):
    """Collection of public telemetry snapshots across time."""

    model_config = ConfigDict(extra="forbid")

    grid_name: str
    snapshots: list[SnapshotObservation] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
