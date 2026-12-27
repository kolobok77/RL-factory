# GridFactory (`RL-factory`)

Self-improving power-grid modeling platform for technical/non-technical loss decomposition and static/dynamic stability analysis under partial observability.

## Implemented Phases (0 -> 1 -> 2 -> 3 -> 4 -> 5 -> 6)

- **Core (`src/grid_factory/core/`)**:
  - `schema.py`: solver-independent Pydantic v2 `Canonical Grid IR` (`GridModel`, `BusSpec`, `LineSpec`, `TransformerSpec`, `GeneratorSpec`, `StaticGenSpec`, `LoadSpec`, `ShuntSpec`, `Provenance`, `ObservationBundle`).
  - `priors.py`: voltage-class engineering priors (`0.4–500 kV`), fuel-type dynamic priors, and bounded IEEE-738-style Dynamic Line Rating (DLR) adjustment.
  - `adapters/pandapower_adapter.py`: vectorized exact bidirectional conversion preserving element IDs, `poly_cost`, transformer taps, signed equivalent `i0_percent`, and cached `use_numba()` acceleration flag (`GRID_FACTORY_NUMBA=0` to disable).
- **Multi-Physics Engine (`src/grid_factory/physics/`)**:
  - `power_flow.py`: AC Power Flow with NR -> DC-init -> flat-init -> homotopic ramp fallback, DLR weather integration, transformer core/winding loss split, and zonal loss attribution.
  - `security.py`: N-1 contingency analysis with multigraph bridge detection, DC PTDF/LODF pre-ranking, and exact AC verification.
  - `voltage_stability.py`: polar Jacobian SVD & reduced Q-V eigenmode participation factors, Kessel-Glavitsch L-index, line FVSI, adaptive continuation PV curve (`lambda_max`), and WECC-convention QV curve margin.
  - `dynamic_stability.py`: aggregate SFR frequency stability (`H_sys`, RoCoF, nadir, UFLS risk), Kron-reduced multi-machine swing transient stability with binary-search CCT, and linearized small-signal damping ratio.
  - `opf_losses.py`: DC/AC OPF (`cost` and `min_loss`), LMPs, congestion detection, finite-difference Loss Sensitivity Factors (LSF), and regression-based separation of non-technical anomalies vs quadratic impedance drift.
- **Synthetic `Twin-Lab` (`src/grid_factory/twin_lab/`)**:
  - `benchmarks.py`: normalized IEEE 14 / 39 / 118 benchmarks with connected zone partitioning, finite thermal limits, dynamic generator parameters, Kamada-Kawai layout coordinates, cached GT stability references, and diurnal correlated time-series generator.
  - `masking.py`: prioritized non-bridge line dropping, voltage-tier / hidden-zone masking, impedance coarsening, zonal load aggregation, partial noisy telemetry, and budgeted `ActiveQueryOracle`.
  - `evaluator.py`: scale-invariant out-of-sample evaluator measuring flow MAE, voltage MAE, loss MAE/MAPE, N-1 critical F1, PV `lambda_max` error, frequency nadir error, and normalized composite score.
- **Closed-Part Inference & Calibration (`src/grid_factory/inference/`)**:
  - `synthesis.py`: Schur-complement Ward equivalents, missing transformer reconnection, capacity-weighted / proxy-guided zonal load disaggregation, and low-kV-safe candidate hidden corridor synthesis.
  - `calibration.py`: fast multi-snapshot physics-informed TRF calibration (`soft_l1` robust loss) reusing a single `pandapowerNet` across diverse operating points with log-impedance bounds and softmax zonal load shares.
  - `ensemble.py`: Randomized MAP uncertainty ensemble yielding epistemic spreads, 90% prediction intervals, coverage reports, and probabilistic N-1 risk scores.
  - `active_sensing.py`: Value-of-Information query ranking and budgeted closed-loop active recalibration via `ActiveQueryOracle`.
- **Physics-Informed GNN Surrogate & Hidden-Link Completion (`src/grid_factory/surrogate/`)**:
  - `graph_data.py`: pure PyTorch graph encoder and exact differentiable AC power-flow physics layer (matching `pandapower` to machine precision on IEEE 14/39) plus diverse operating-point dataset generation.
  - `pi_gnn.py`: gated edge-conditioned message-passing `PhysicsInformedGridGNN` with hard bus-type state constraints, Kirchhoff residual training, observation-only semi-supervised adaptation, single-pass batched N-1 screening, and safe `weights_only=True` checkpointing.
  - `link_completion.py`: `HiddenLinkGNN` trained strictly self-supervised via random non-bridge line masking, paired with physics-gated greedy topology completion verifying improvement on public telemetry.
- **RL-Factory Self-Improvement Loop & Model Registry (`src/grid_factory/rl_factory/`)**:
  - `registry.py`: zero-GT-leakage public holdout evaluator (`evaluate_public_holdout`), strict promotion gate (`PromotionGateConfig`), and atomic JSON-backed versioned `ModelRegistry` with rollback and dashboard summary export.
  - `evolution.py`: separable CMA-ES continuous parameter refinement (`run_cma_es_refinement`) reusing a single `pandapowerNet`, plus 2D `(topo_bin, impedance_bin)` `MAPElitesArchive` quality-diversity exploration (`run_map_elites_search`).
  - `ppo_controller.py`: CPU PyTorch clipped PPO meta-controller with dynamic action masking, synthetic meta-MDP pretraining, GAE updates, and safe `weights_only=True` checkpointing.
  - `loop.py`: closed-loop `run_self_improvement_loop` orchestrating calibration, sep-CMA-ES, MAP-Elites, multi-topology `HiddenLinkGNN` completion, budgeted active queries, and PI-GNN adaptation behind a strict out-of-sample promotion gate.
- **Interactive Dashboard & HTML Report (`src/grid_factory/dashboard/`)**:
  - `report_builder.py`: JSON-safe `DashboardSnapshot` combining topology, provenance, losses/OPF, N-1, PV/QV, frequency/transient stability curves, and `ModelRegistry` history.
  - `html_export.py`: self-contained zero-network interactive HTML dashboard (SVG network map with zone/provenance filters & inspector, loss decomposition, stability plots, RL-Factory version chart, light/dark toggle).
  - `app.py`: FastAPI REST backend & live web UI (`/`, `/api/health`, `/api/snapshot`, `/api/analyze`, `/api/registry`, `/api/registry/rollback/{version}`, `/api/evolve`, `/api/report.html`).

## Installation

```bash
pip install -e ".[dev]"
# Optional extras: fast numba acceleration, CPU PyTorch ML surrogates, and FastAPI dashboard
pip install -e ".[dev,fast,web]"
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install --no-deps -e ".[ml]"
```

## Usage

```bash
# Run full multi-physics analysis on IEEE 39
grid-factory analyze --case ieee39

# Run Twin-Lab partial-observability masking & anomaly benchmark
grid-factory benchmark-mask --case ieee39 --steps 12

# Run Phase 3 calibration, ensemble UQ, and active sensing on held-out slices
grid-factory calibrate --case ieee39 --steps 12 --members 4 --active-rounds 2

# Run Phase 4 PI-GNN surrogate, N-1 screening, and hidden-link completion
grid-factory surrogate --case ieee39 --n-samples 60 --epochs 40 --steps 9

# Run Phase 5 RL-Factory self-improvement loop with walk-forward promotion gate
grid-factory evolve --case ieee39 --steps 9 --iterations 4 --budget 5.0

# Export self-contained zero-network HTML dashboard report
grid-factory report --case ieee39 --output grid_factory_report.html --registry-dir .grid_factory_registry

# Launch interactive FastAPI dashboard server
grid-factory dashboard --case ieee39 --port 8000

# Run test suite
pytest -v
```

## Planned Next Phases

- **Phase 7**: Real open-data ingestion connectors (OSM, Open-Meteo, WRI GPPD, ENTSO-E / CSV telemetry).
