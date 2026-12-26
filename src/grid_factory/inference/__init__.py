"""Phase 3 inference: closed-part synthesis, physics calibration, ensemble UQ, and active sensing."""

from grid_factory.inference.active_sensing import (
    ActiveCalibrationResult,
    ActiveRoundRecord,
    QueryRecommendation,
    rank_active_queries,
    run_active_calibration_loop,
)
from grid_factory.inference.calibration import (
    CalibrationConfig,
    CalibrationResult,
    calibrate_grid,
)
from grid_factory.inference.ensemble import (
    CalibratedEnsemble,
    EnsembleCoverageReport,
    EnsembleMember,
    EnsembleSnapshotForecast,
    build_calibrated_ensemble,
)
from grid_factory.inference.synthesis import (
    WardEquivalentResult,
    compute_ward_equivalent,
    disaggregate_zonal_loads,
    infer_missing_transformers,
    synthesize_hidden_corridors,
)

__all__ = [
    "ActiveCalibrationResult",
    "ActiveRoundRecord",
    "CalibratedEnsemble",
    "CalibrationConfig",
    "CalibrationResult",
    "EnsembleCoverageReport",
    "EnsembleMember",
    "EnsembleSnapshotForecast",
    "QueryRecommendation",
    "WardEquivalentResult",
    "build_calibrated_ensemble",
    "calibrate_grid",
    "compute_ward_equivalent",
    "disaggregate_zonal_loads",
    "infer_missing_transformers",
    "rank_active_queries",
    "run_active_calibration_loop",
    "synthesize_hidden_corridors",
]
