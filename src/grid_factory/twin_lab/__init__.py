"""Synthetic Twin-Lab benchmark suite, masking operators, query oracle, and evaluator."""

from grid_factory.twin_lab.benchmarks import (
    GroundTruthSnapshot,
    TwinGroundTruthDataset,
    generate_timeseries_dataset,
    load_ieee_benchmark,
)
from grid_factory.twin_lab.evaluator import EvaluationReport, evaluate_candidate_grid
from grid_factory.twin_lab.masking import (
    ActiveQueryOracle,
    MaskConfig,
    MaskedTwinProblem,
    apply_mask,
)

__all__ = [
    "ActiveQueryOracle",
    "EvaluationReport",
    "GroundTruthSnapshot",
    "MaskConfig",
    "MaskedTwinProblem",
    "TwinGroundTruthDataset",
    "apply_mask",
    "evaluate_candidate_grid",
    "generate_timeseries_dataset",
    "load_ieee_benchmark",
]
