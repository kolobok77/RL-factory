# GridFactory (`RL-factory`)

Self-improving power-grid modeling platform for technical/non-technical loss decomposition and static/dynamic stability analysis under partial observability.

## Implemented Phases (0 -> 1 -> 2)

- **Core (`src/grid_factory/core/`)**:
  - `schema.py`: solver-independent Pydantic v2 `Canonical Grid IR` (`GridModel`, `BusSpec`, `LineSpec`, `TransformerSpec`, `GeneratorSpec`, `StaticGenSpec`, `LoadSpec`, `ShuntSpec`, `Provenance`, `ObservationBundle`).
  - `priors.py`: voltage-class engineering priors (`0.4–500 kV`), fuel-type dynamic priors, and bounded IEEE-738-style Dynamic Line Rating (DLR) adjustment.
  - `adapters/pandapower_adapter.py`: exact bidirectional conversion preserving element IDs, `poly_cost`, transformer taps, and signed equivalent `i0_percent` (verified `0.00e+00` mismatch on IEEE 14, 39, and 118).
- **Multi-Physics Engine (`src/grid_factory/physics/`)**:
  - `power_flow.py`: AC Power Flow with NR -> DC-init -> flat-init -> homotopic ramp fallback, DLR weather integration, transformer core/winding loss split, and zonal loss attribution.
  - `security.py`: N-1 contingency analysis with multigraph bridge detection (correctly distinguishing parallel lines from bridges), DC PTDF/LODF pre-ranking, and exact AC verification.
  - `voltage_stability.py`: polar Jacobian SVD & reduced Q-V eigenmode participation factors, Kessel-Glavitsch L-index, line FVSI, adaptive continuation PV curve (`lambda_max`), and WECC-convention QV curve margin.
  - `dynamic_stability.py`: aggregate SFR frequency stability (inertia `H_sys`, RoCoF, nadir, UFLS risk), Kron-reduced multi-machine swing transient stability with binary-search CCT, and linearized small-signal damping ratio.
  - `opf_losses.py`: DC/AC OPF (`cost` and `min_loss`), LMPs, congestion detection, finite-difference Loss Sensitivity Factors (LSF), and regression-based separation of non-technical anomalies vs quadratic impedance drift.
- **Synthetic `Twin-Lab` (`src/grid_factory/twin_lab/`)**:
  - `benchmarks.py`: normalized IEEE 14 / 39 / 118 benchmarks with connected zone partitioning, finite thermal limits, dynamic generator parameters, Kamada-Kawai layout coordinates, and diurnal correlated time-series generator.
  - `masking.py`: non-bridge line dropping, voltage-tier / hidden-zone masking, impedance coarsening, zonal load aggregation, partial noisy telemetry, and budgeted `ActiveQueryOracle`.
  - `evaluator.py`: out-of-sample evaluator measuring flow MAE, voltage MAE, loss MAE/MAPE, N-1 critical F1, PV `lambda_max` error, frequency nadir error, and normalized composite score.

## Installation

```bash
pip install -e ".[dev]"
```

## Usage

```bash
# Run full multi-physics analysis on IEEE 39
grid-factory analyze --case ieee39

# Run Twin-Lab partial-observability masking & anomaly benchmark
grid-factory benchmark-mask --case ieee39 --steps 12

# Run test suite
pytest -v
```

## Planned Next Phases

- **Phase 3**: Hidden-grid reconstruction (Ward/REI equivalents, disaggregation), multi-snapshot calibration, and uncertainty-quantified ensemble.
- **Phase 4**: Physics-informed GNN surrogate and hidden-link/parameter predictor (CPU PyTorch).
- **Phase 5**: Self-improvement loop (`RL-Factory`: MAP-Elites/CMA-ES + PPO + out-of-sample promotion gate and model registry).
- **Phase 6**: Interactive FastAPI dashboard and self-contained HTML report export.
- **Phase 7**: Real open-data ingestion connectors (OSM, Open-Meteo, WRI GPPD, ENTSO-E / CSV telemetry).
