"""FastAPI interactive dashboard backend exposing GridFactory analysis, registry, and HTML export."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from grid_factory.dashboard.html_export import render_html_report
from grid_factory.dashboard.report_builder import DashboardSnapshot, build_dashboard_snapshot
from grid_factory.rl_factory import ModelRegistry, SelfImprovementConfig, run_self_improvement_loop
from grid_factory.twin_lab import (
    ActiveQueryOracle,
    MaskConfig,
    apply_mask,
    generate_timeseries_dataset,
    load_ieee_benchmark,
)


class AnalyzeRequest(BaseModel):
    case: Literal["ieee14", "ieee39", "ieee118"] = "ieee39"
    zones: int = Field(default=3, ge=1, le=8)
    seed: int = 42
    include_opf: bool = True


class EvolveRequest(BaseModel):
    case: Literal["ieee14", "ieee39", "ieee118"] = "ieee14"
    zones: int = Field(default=3, ge=1, le=8)
    steps: int = Field(default=6, ge=4, le=48)
    drop_frac: float = Field(default=0.10, ge=0.0, le=0.4)
    iterations: int = Field(default=2, ge=1, le=10)
    budget: float = Field(default=3.0, ge=0.0, le=20.0)
    no_surrogate: bool = True
    seed: int = 42


def create_dashboard_app(
    initial_snapshot: DashboardSnapshot | None = None,
    default_case: str = "ieee14",
    registry_dir: str | Path | None = None,
    include_opf: bool = True,
) -> FastAPI:
    """Create a FastAPI app serving the interactive GridFactory dashboard and REST API."""
    app = FastAPI(title="GridFactory Dashboard", version="0.1.0")
    reg_path = Path(registry_dir) if registry_dir is not None else None

    state: dict[str, Any] = {
        "snapshot": initial_snapshot,
        "registry_dir": reg_path,
        "default_case": default_case,
        "include_opf": include_opf,
    }

    def _get_snapshot() -> DashboardSnapshot:
        if state["snapshot"] is None:
            state["snapshot"] = build_dashboard_snapshot(
                case_name=state["default_case"],
                registry_dir=state["registry_dir"],
                include_opf=bool(state["include_opf"]),
            )
        return state["snapshot"]

    def _empty_registry() -> dict[str, Any]:
        return {
            "registry_dir": str(state["registry_dir"]) if state["registry_dir"] is not None else None,
            "n_versions": 0,
            "champion_version": None,
            "champion_public_score": 0.0,
            "versions": [],
        }

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(render_html_report(_get_snapshot(), api_mode=True))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        snap: DashboardSnapshot | None = state["snapshot"]
        return {
            "status": "ok",
            "case": snap.case_name if snap is not None else state["default_case"],
            "registry_dir": str(state["registry_dir"]) if state["registry_dir"] is not None else None,
        }

    @app.get("/api/snapshot")
    def get_snapshot() -> dict[str, Any]:
        return _get_snapshot().model_dump()

    @app.post("/api/analyze")
    def run_analyze(req: AnalyzeRequest) -> dict[str, Any]:
        snap = build_dashboard_snapshot(
            case_name=req.case,
            zones=req.zones,
            seed=req.seed,
            registry_dir=state["registry_dir"],
            include_opf=req.include_opf,
        )
        state["snapshot"] = snap
        state["default_case"] = req.case
        return snap.model_dump()

    @app.get("/api/registry")
    def get_registry() -> dict[str, Any]:
        rdir: Path | None = state["registry_dir"]
        if rdir is not None and (rdir / "registry.json").exists():
            return ModelRegistry(rdir).export_summary()
        return _empty_registry()

    @app.post("/api/registry/rollback/{version}")
    def rollback_registry(version: int) -> dict[str, Any]:
        rdir: Path | None = state["registry_dir"]
        if rdir is None or not (rdir / "registry.json").exists():
            raise HTTPException(status_code=404, detail="Model registry not initialized")
        reg = ModelRegistry(rdir)
        try:
            reg.rollback_to(version)
            _rec, grid = reg.load_version(version)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        snap = build_dashboard_snapshot(
            grid=grid,
            case_name=str(grid.metadata.get("case_name", state["default_case"])),
            registry_dir=rdir,
            include_opf=bool(state["include_opf"]),
        )
        state["snapshot"] = snap
        return {
            "champion_version": version,
            "registry": reg.export_summary(),
            "snapshot": snap.model_dump(),
        }

    @app.post("/api/evolve")
    def run_evolve(req: EvolveRequest) -> dict[str, Any]:
        if state["registry_dir"] is None:
            state["registry_dir"] = Path(tempfile.mkdtemp(prefix="gf_registry_"))
        rdir: Path = state["registry_dir"]

        base = load_ieee_benchmark(req.case, n_zones=req.zones, seed=req.seed)
        ds = generate_timeseries_dataset(base, n_steps=req.steps, seed=req.seed)
        problem = apply_mask(
            ds,
            MaskConfig(
                seed=req.seed,
                drop_line_fraction=req.drop_frac,
                hidden_zone=base.zones()[-1],
                active_query_budget=req.budget,
            ),
        )
        oracle = ActiveQueryOracle(ds, problem, budget=req.budget, seed=req.seed) if req.budget > 0.0 else None
        n_steps = req.steps
        n_val = max(1, int(round(n_steps * 0.30)))
        n_train = max(2, n_steps - n_val)
        evo_cfg = SelfImprovementConfig(
            n_iterations=req.iterations,
            pretrain_ppo_episodes=16,
            train_surrogate=not req.no_surrogate,
            cma_generations=3,
            cma_pop_size=6,
            map_elites_iterations=6,
            link_gnn_epochs=10,
            seed=req.seed,
        )
        rep = run_self_improvement_loop(
            problem.observed_grid,
            problem.observations,
            registry_dir=rdir,
            oracle=oracle,
            train_steps=list(range(n_train)),
            gate_val_steps=list(range(n_train, n_steps)),
            config=evo_cfg,
        )
        snap = build_dashboard_snapshot(
            grid=rep.champion_grid,
            case_name=req.case,
            zones=req.zones,
            seed=req.seed,
            registry_dir=rdir,
            include_opf=bool(state["include_opf"]),
        )
        state["snapshot"] = snap
        state["default_case"] = req.case
        return {
            "champion_version": rep.champion_version,
            "n_promotions": rep.n_promotions,
            "n_rejections": rep.n_rejections,
            "registry": ModelRegistry(rdir).export_summary(),
            "snapshot": snap.model_dump(),
        }

    @app.get("/api/report.html")
    def download_report() -> Response:
        html = render_html_report(_get_snapshot(), api_mode=False)
        return Response(
            content=html,
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="grid_factory_report.html"'},
        )

    return app
