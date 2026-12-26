"""Multi-physics analysis engine: AC PF, N-1, PV/QV, dynamic/frequency, OPF, and loss anomalies."""

from grid_factory.physics.dynamic_stability import (
    FrequencyStabilityResult,
    SmallSignalResult,
    TransientStabilityResult,
    analyze_frequency_stability,
    analyze_transient_stability,
)
from grid_factory.physics.opf_losses import (
    AnomalousLossReport,
    OPFResult,
    ZoneAnomalyResult,
    compute_loss_sensitivity_factors,
    detect_anomalous_losses,
    run_opf_analysis,
)
from grid_factory.physics.power_flow import (
    PowerFlowResult,
    apply_dlr_to_grid,
    run_ac_power_flow,
)
from grid_factory.physics.security import (
    ContingencyCaseResult,
    DCShiftFactors,
    N1SecurityReport,
    compute_dc_ptdf_lodf,
    run_n1_analysis,
)
from grid_factory.physics.voltage_stability import (
    JacobianStabilityResult,
    PVCurveResult,
    QVCurveResult,
    VoltageIndexResult,
    compute_jacobian_stability,
    compute_pv_curve,
    compute_qv_curve,
    compute_voltage_stability_indices,
)

__all__ = [
    "AnomalousLossReport",
    "ContingencyCaseResult",
    "DCShiftFactors",
    "FrequencyStabilityResult",
    "JacobianStabilityResult",
    "N1SecurityReport",
    "OPFResult",
    "PVCurveResult",
    "PowerFlowResult",
    "QVCurveResult",
    "SmallSignalResult",
    "TransientStabilityResult",
    "VoltageIndexResult",
    "ZoneAnomalyResult",
    "analyze_frequency_stability",
    "analyze_transient_stability",
    "apply_dlr_to_grid",
    "compute_dc_ptdf_lodf",
    "compute_jacobian_stability",
    "compute_loss_sensitivity_factors",
    "compute_pv_curve",
    "compute_qv_curve",
    "compute_voltage_stability_indices",
    "detect_anomalous_losses",
    "run_ac_power_flow",
    "run_n1_analysis",
    "run_opf_analysis",
]
