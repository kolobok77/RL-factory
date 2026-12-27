"""Tests for Phase 6 dashboard: snapshot builder, zero-network HTML export, FastAPI API, and CLI report."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from grid_factory.cli import main as cli_main
from grid_factory.dashboard import (
    build_dashboard_snapshot,
    create_dashboard_app,
    export_html_report,
    render_html_report,
)
from grid_factory.rl_factory import ModelRegistry, PublicHoldoutMetrics
from grid_factory.twin_lab import load_ieee_benchmark


def test_build_dashboard_snapshot_ieee14_complete_and_json_safe() -> None:
    snap = build_dashboard_snapshot(case_name="ieee14", zones=3, seed=42, include_opf=True)
    raw = json.dumps(snap.model_dump(), allow_nan=False)
    assert len(raw) > 500
    assert snap.summary["n_buses"] == 14
    assert snap.summary["pf_converged"] is True
    assert len(snap.nodes) == 14
    assert len(snap.branches) > 10
    assert snap.loss_breakdown["total_loss_mw"] > 0.0
    assert snap.n1_security["n_total"] > 0
    assert len(snap.voltage_stability["pv_curve"]["lambdas"]) >= 2
    assert len(snap.dynamic_stability["freq_curve"]["t_s"]) >= 2
    assert snap.opf is not None


def test_render_and_export_self_contained_html_report(tmp_path: Path) -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    reg_dir = tmp_path / "reg"
    reg = ModelRegistry(reg_dir)
    reg.register_candidate(
        grid,
        PublicHoldoutMetrics(
            n_eval_steps=2,
            convergence_rate=1.0,
            obs_flow_mae_mw=10.0,
            obs_vm_mae_pu=0.01,
            obs_zone_loss_mape_pct=12.0,
            obs_mismatch_cost=0.4,
            public_score=0.72,
        ),
        source="baseline",
    )

    snap = build_dashboard_snapshot(grid=grid, case_name="ieee14", registry_dir=reg_dir, include_opf=False)
    html = render_html_report(snap, api_mode=False)

    # Zero external CDN or remote script/link URLs allowed.
    ext_tags = re.findall(r"<(?:script|link)[^>]+(?:src|href)\s*=\s*['\"]https?://", html, flags=re.IGNORECASE)
    assert ext_tags == []

    # Embedded snapshot JSON must parse cleanly.
    m = re.search(r'<script id="grid-factory-snapshot" type="application/json">(.*?)</script>', html, flags=re.DOTALL)
    assert m is not None
    embedded = json.loads(m.group(1).replace("<\\/", "</"))
    assert embedded["case_name"] == "ieee14"
    assert embedded["registry"]["champion_version"] == 1
    assert "topo-svg-wrap" in html
    assert "pv-chart" in html
    assert "evo-chart" in html

    out_path = export_html_report(snap, tmp_path / "reports" / "ieee14.html")
    assert out_path.exists()
    assert out_path.stat().st_size > 10000


def test_fastapi_dashboard_endpoints_health_snapshot_analyze_and_report() -> None:
    snap = build_dashboard_snapshot(case_name="ieee14", zones=3, seed=42, include_opf=False)
    app = create_dashboard_app(initial_snapshot=snap, default_case="ieee14", include_opf=False)
    client = TestClient(app)

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "GridFactory" in r_root.text
    assert "const API_MODE = true;" in r_root.text

    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["status"] == "ok"

    r_s = client.get("/api/snapshot")
    assert r_s.status_code == 200
    assert r_s.json()["summary"]["n_buses"] == 14

    r_a = client.post("/api/analyze", json={"case": "ieee14", "zones": 2, "seed": 7, "include_opf": False})
    assert r_a.status_code == 200
    assert r_a.json()["summary"]["n_zones"] == 2

    r_rep = client.get("/api/report.html")
    assert r_rep.status_code == 200
    assert "attachment" in r_rep.headers.get("content-disposition", "")
    assert "const API_MODE = false;" in r_rep.text


def test_fastapi_registry_and_rollback_endpoint(tmp_path: Path) -> None:
    grid = load_ieee_benchmark("ieee14", n_zones=3, seed=42)
    reg_dir = tmp_path / "reg"
    reg = ModelRegistry(reg_dir)
    reg.register_candidate(
        grid,
        PublicHoldoutMetrics(
            n_eval_steps=2,
            convergence_rate=1.0,
            obs_flow_mae_mw=18.0,
            obs_vm_mae_pu=0.02,
            obs_zone_loss_mape_pct=25.0,
            obs_mismatch_cost=1.2,
            public_score=0.50,
        ),
        source="baseline",
    )
    reg.register_candidate(
        grid,
        PublicHoldoutMetrics(
            n_eval_steps=2,
            convergence_rate=1.0,
            obs_flow_mae_mw=10.0,
            obs_vm_mae_pu=0.01,
            obs_zone_loss_mape_pct=12.0,
            obs_mismatch_cost=0.5,
            public_score=0.72,
        ),
        source="physics_calibrate",
    )

    app = create_dashboard_app(default_case="ieee14", registry_dir=reg_dir, include_opf=False)
    client = TestClient(app)

    r_reg = client.get("/api/registry")
    assert r_reg.status_code == 200
    assert r_reg.json()["champion_version"] == 2

    r_bad = client.post("/api/registry/rollback/999")
    assert r_bad.status_code == 404

    r_rb = client.post("/api/registry/rollback/1")
    assert r_rb.status_code == 200
    assert r_rb.json()["champion_version"] == 1
    assert r_rb.json()["registry"]["champion_version"] == 1


def test_fastapi_evolve_endpoint_smoke(tmp_path: Path) -> None:
    reg_dir = tmp_path / "evo_reg"
    app = create_dashboard_app(default_case="ieee14", registry_dir=reg_dir, include_opf=False)
    client = TestClient(app)

    r_ev = client.post(
        "/api/evolve",
        json={"case": "ieee14", "zones": 3, "steps": 6, "iterations": 2, "budget": 3.0, "no_surrogate": True, "seed": 42},
    )
    assert r_ev.status_code == 200
    data = r_ev.json()
    assert data["registry"]["n_versions"] == 3
    assert data["snapshot"]["registry"]["champion_version"] == data["champion_version"]


def test_cli_report_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_file = tmp_path / "smoke_report.html"
    rc = cli_main(["report", "--case", "ieee14", "--output", str(out_file), "--no-opf", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["case"] == "ieee14"
    assert Path(payload["output_path"]).exists()
    assert payload["bytes"] > 10000
