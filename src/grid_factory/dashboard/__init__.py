"""Phase 6 dashboard: multi-physics snapshot builder, self-contained HTML export, and FastAPI app."""

from grid_factory.dashboard.app import AnalyzeRequest, EvolveRequest, create_dashboard_app
from grid_factory.dashboard.html_export import export_html_report, render_html_report
from grid_factory.dashboard.report_builder import (
    DashboardSnapshot,
    TopologyBranch,
    TopologyNode,
    build_dashboard_snapshot,
)

__all__ = [
    "AnalyzeRequest",
    "DashboardSnapshot",
    "EvolveRequest",
    "TopologyBranch",
    "TopologyNode",
    "build_dashboard_snapshot",
    "create_dashboard_app",
    "export_html_report",
    "render_html_report",
]
