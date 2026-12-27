"""Zero-GT-leakage public holdout evaluator, promotion gate, and versioned model registry."""

from __future__ import annotations

import json
import math
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from grid_factory.core.schema import GridModel, ObservationBundle
from grid_factory.physics.dynamic_stability import analyze_frequency_stability
from grid_factory.physics.power_flow import run_ac_power_flow
from grid_factory.physics.voltage_stability import compute_pv_curve
from grid_factory.twin_lab.evaluator import _scale_grid_to_zone_totals


class PublicHoldoutMetrics(BaseModel):
    n_eval_steps: int
    convergence_rate: float
    obs_flow_mae_mw: float = 0.0
    obs_vm_mae_pu: float = 0.0
    obs_zone_loss_mape_pct: float = 0.0
    obs_mismatch_cost: float = 0.0
    public_score: float = 0.0
    stability_feasible: bool | None = None
    zone_residual_stats: dict[str, float] = Field(default_factory=dict)


class PromotionGateConfig(BaseModel):
    min_public_score_gain: float = 0.002
    max_mismatch_ratio: float = 0.992
    min_convergence_rate: float = 0.95
    max_vm_regression_pu: float = 0.008
    require_stability_feasible: bool = False


class PromotionDecision(BaseModel):
    promoted: bool
    reason: str
    champion_version: int | None
    candidate_version: int
    score_delta: float
    mismatch_delta: float


class ModelVersionRecord(BaseModel):
    version: int
    timestamp_utc: str
    parent_version: int | None = None
    source: str
    is_champion: bool = False
    promoted: bool = False
    promotion_reason: str = ""
    grid_filename: str
    surrogate_ckpt_filename: str | None = None
    public_metrics: PublicHoldoutMetrics
    twin_gt_metrics: dict[str, float] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def evaluate_public_holdout(
    candidate_grid: GridModel,
    observations: ObservationBundle,
    eval_steps: list[int] | None = None,
    include_stability_sanity: bool = False,
) -> PublicHoldoutMetrics:
    """Evaluate a candidate grid strictly against public telemetry snapshots (zero GT access)."""
    if eval_steps is not None:
        step_set = set(eval_steps)
        snaps = [s for s in observations.snapshots if s.step_index in step_set]
    else:
        snaps = list(observations.snapshots)
    if not snaps:
        return PublicHoldoutMetrics(n_eval_steps=0, convergence_rate=0.0, obs_mismatch_cost=1e6, public_score=0.0)

    all_p_obs = [abs(v) for s in snaps for v in s.observed_line_p_from_mw.values()]
    flow_scale = max(float(np.median(all_p_obs)) if all_p_obs else 20.0, 15.0)
    vm_scale = 0.015
    all_l_obs = [abs(v) for s in snaps for v in s.zone_reported_loss_mw.values()]
    loss_scale = max(0.20 * (float(np.median(all_l_obs)) if all_l_obs else 10.0), 1.5)

    flow_errs: list[float] = []
    vm_errs: list[float] = []
    loss_mapes: list[float] = []
    norm_sq_res: list[float] = []
    zone_res_acc: dict[str, list[float]] = {}
    n_conv = 0

    for snap in snaps:
        g_step = _scale_grid_to_zone_totals(
            candidate_grid,
            snap.zone_load_p_mw,
            snap.zone_load_q_mvar,
            snap.zone_gen_p_mw,
        )
        out_set = set(snap.outaged_lines)
        for ln in g_step.lines:
            if ln.line_id in out_set:
                ln.in_service = False

        pf = run_ac_power_flow(
            g_step,
            ambient_temp_c=snap.ambient_temp_c,
            wind_speed_ms=snap.wind_speed_ms,
        )
        if not pf.converged:
            continue
        n_conv += 1

        for lid, p_obs in snap.observed_line_p_from_mw.items():
            p_hat = pf.line_p_from_mw.get(lid, 0.0)
            err = abs(p_hat - p_obs)
            flow_errs.append(err)
            norm_sq_res.append(((p_hat - p_obs) / flow_scale) ** 2)

        for bid, v_obs in snap.observed_bus_vm_pu.items():
            if bid not in pf.bus_vm_pu:
                continue
            v_hat = pf.bus_vm_pu[bid]
            err = abs(v_hat - v_obs)
            vm_errs.append(err)
            norm_sq_res.append(((v_hat - v_obs) / vm_scale) ** 2)

        for z, l_obs in snap.zone_reported_loss_mw.items():
            l_hat = pf.zone_loss_p_mw.get(z, 0.0)
            err = abs(l_hat - l_obs)
            loss_mapes.append(err / max(abs(l_obs), 0.5) * 100.0)
            r_z = 0.8 * (l_hat - l_obs) / loss_scale
            norm_sq_res.append(r_z * r_z)
            zone_res_acc.setdefault(z, []).append(abs(r_z))

    conv_rate = n_conv / len(snaps)
    flow_mae = float(np.mean(flow_errs)) if flow_errs else 999.0
    vm_mae = float(np.mean(vm_errs)) if vm_errs else 1.0
    loss_mape = float(np.mean(loss_mapes)) if loss_mapes else 100.0
    # Mean normalized squared residual per observation keeps cost comparable even after adding sensors.
    mismatch_cost = float(0.5 * np.mean(norm_sq_res)) if norm_sq_res else 1e6

    s_flow = math.exp(-flow_mae / (0.45 * flow_scale))
    s_vm = math.exp(-vm_mae / 0.03)
    s_loss = math.exp(-loss_mape / 30.0)
    public_score = conv_rate * (0.40 * s_flow + 0.25 * s_vm + 0.35 * s_loss)
    public_score = float(max(0.0, min(1.0, public_score)))

    stability_feasible: bool | None = None
    if include_stability_sanity and conv_rate > 0.0:
        pv = compute_pv_curve(candidate_grid)
        fr = analyze_frequency_stability(candidate_grid)
        stability_feasible = bool(pv.converged and pv.lambda_max >= 1.0 and fr.converged)

    zone_stats = {z: float(np.mean(vals)) for z, vals in zone_res_acc.items() if vals}

    return PublicHoldoutMetrics(
        n_eval_steps=len(snaps),
        convergence_rate=float(conv_rate),
        obs_flow_mae_mw=flow_mae,
        obs_vm_mae_pu=vm_mae,
        obs_zone_loss_mape_pct=loss_mape,
        obs_mismatch_cost=mismatch_cost,
        public_score=public_score,
        stability_feasible=stability_feasible,
        zone_residual_stats=zone_stats,
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


class ModelRegistry:
    """Atomic JSON-backed versioned registry enforcing out-of-sample promotion gates and rollback."""

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.registry_dir / "registry.json"
        self._records: list[ModelVersionRecord] = []
        if self._index_path.exists():
            raw = json.loads(self._index_path.read_text(encoding="utf-8"))
            self._records = [ModelVersionRecord.model_validate(item) for item in raw.get("versions", [])]

    def _save_index(self) -> None:
        champ = next((r.version for r in self._records if r.is_champion), None)
        payload = {
            "champion_version": champ,
            "n_versions": len(self._records),
            "versions": [r.model_dump() for r in self._records],
        }
        _atomic_write_text(self._index_path, json.dumps(payload, indent=2))

    def _next_version(self) -> int:
        return max((r.version for r in self._records), default=0) + 1

    def _current_champion_record(self) -> ModelVersionRecord | None:
        for r in reversed(self._records):
            if r.is_champion:
                return r
        return None

    def register_candidate(
        self,
        grid: GridModel,
        public_metrics: PublicHoldoutMetrics,
        source: str,
        parent_version: int | None = None,
        surrogate_ckpt_path: str | Path | None = None,
        twin_gt_metrics: dict[str, float] | None = None,
        metadata: dict[str, Any] | None = None,
        gate_config: PromotionGateConfig | None = None,
        baseline_metrics_override: PublicHoldoutMetrics | None = None,
    ) -> tuple[ModelVersionRecord, PromotionDecision]:
        """Persist a candidate model version and promote only if it clears the promotion gate."""
        gate = gate_config or PromotionGateConfig()
        version = self._next_version()
        grid_filename = f"v{version:04d}_grid.json"
        _atomic_write_text(self.registry_dir / grid_filename, grid.model_dump_json(indent=2))

        ckpt_filename: str | None = None
        if surrogate_ckpt_path is not None:
            src_ckpt = Path(surrogate_ckpt_path)
            if src_ckpt.exists():
                ckpt_filename = f"v{version:04d}_surrogate.pt"
                dst_ckpt = self.registry_dir / ckpt_filename
                if src_ckpt.resolve() != dst_ckpt.resolve():
                    shutil.copy2(src_ckpt, dst_ckpt)

        champ = self._current_champion_record()
        champ_ver = champ.version if champ is not None else None
        if parent_version is None and champ_ver is not None:
            parent_version = champ_ver

        if champ is None:
            promoted = public_metrics.convergence_rate > 0.0
            reason = "initial_baseline" if promoted else "initial_non_converged"
            score_delta = public_metrics.public_score
            mismatch_delta = 0.0
        else:
            ref = baseline_metrics_override if baseline_metrics_override is not None else champ.public_metrics
            score_delta = public_metrics.public_score - ref.public_score
            mismatch_delta = public_metrics.obs_mismatch_cost - ref.obs_mismatch_cost

            if public_metrics.convergence_rate < gate.min_convergence_rate:
                promoted = False
                reason = f"conv_rate {public_metrics.convergence_rate:.2f} < {gate.min_convergence_rate:.2f}"
            elif gate.require_stability_feasible and public_metrics.stability_feasible is False:
                promoted = False
                reason = "stability_infeasible"
            elif public_metrics.obs_vm_mae_pu > ref.obs_vm_mae_pu + gate.max_vm_regression_pu:
                promoted = False
                reason = (
                    f"vm_mae regressed {ref.obs_vm_mae_pu:.4f} -> {public_metrics.obs_vm_mae_pu:.4f} pu"
                )
            elif score_delta >= gate.min_public_score_gain:
                promoted = True
                reason = f"score_gain +{score_delta:.4f}"
            elif (
                ref.obs_mismatch_cost > 0.0
                and public_metrics.obs_mismatch_cost <= ref.obs_mismatch_cost * gate.max_mismatch_ratio
                and score_delta >= -0.002
            ):
                promoted = True
                reason = f"mismatch_drop {ref.obs_mismatch_cost:.4f} -> {public_metrics.obs_mismatch_cost:.4f}"
            else:
                promoted = False
                reason = f"insufficient_gain (d_score={score_delta:+.4f}, d_cost={mismatch_delta:+.4f})"

        if promoted:
            for rec in self._records:
                rec.is_champion = False

        record = ModelVersionRecord(
            version=version,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            parent_version=parent_version,
            source=source,
            is_champion=promoted,
            promoted=promoted,
            promotion_reason=reason,
            grid_filename=grid_filename,
            surrogate_ckpt_filename=ckpt_filename,
            public_metrics=public_metrics,
            twin_gt_metrics=twin_gt_metrics,
            metadata=metadata or {},
        )
        self._records.append(record)
        self._save_index()

        decision = PromotionDecision(
            promoted=promoted,
            reason=reason,
            champion_version=version if promoted else champ_ver,
            candidate_version=version,
            score_delta=float(score_delta),
            mismatch_delta=float(mismatch_delta),
        )
        return record, decision

    def get_champion(self) -> tuple[ModelVersionRecord, GridModel] | None:
        champ = self._current_champion_record()
        if champ is None:
            return None
        grid = GridModel.model_validate_json((self.registry_dir / champ.grid_filename).read_text(encoding="utf-8"))
        return champ, grid

    def load_version(self, version: int) -> tuple[ModelVersionRecord, GridModel]:
        for rec in self._records:
            if rec.version == version:
                grid = GridModel.model_validate_json((self.registry_dir / rec.grid_filename).read_text(encoding="utf-8"))
                return rec, grid
        raise KeyError(f"Model version {version} not found in registry {self.registry_dir}")

    def rollback_to(self, version: int) -> ModelVersionRecord:
        target: ModelVersionRecord | None = None
        for rec in self._records:
            if rec.version == version:
                target = rec
        if target is None:
            raise KeyError(f"Model version {version} not found in registry {self.registry_dir}")
        for rec in self._records:
            rec.is_champion = rec.version == version
        self._save_index()
        return target

    def history(self) -> list[ModelVersionRecord]:
        return list(self._records)

    def export_summary(self) -> dict[str, Any]:
        champ = self._current_champion_record()
        return {
            "registry_dir": str(self.registry_dir),
            "n_versions": len(self._records),
            "champion_version": champ.version if champ is not None else None,
            "champion_public_score": champ.public_metrics.public_score if champ is not None else 0.0,
            "versions": [
                {
                    "version": r.version,
                    "parent_version": r.parent_version,
                    "source": r.source,
                    "is_champion": r.is_champion,
                    "promoted": r.promoted,
                    "reason": r.promotion_reason,
                    "public_score": round(r.public_metrics.public_score, 4),
                    "obs_mismatch_cost": round(r.public_metrics.obs_mismatch_cost, 4),
                    "obs_flow_mae_mw": round(r.public_metrics.obs_flow_mae_mw, 3),
                    "obs_vm_mae_pu": round(r.public_metrics.obs_vm_mae_pu, 4),
                    "obs_zone_loss_mape_pct": round(r.public_metrics.obs_zone_loss_mape_pct, 2),
                }
                for r in self._records
            ],
        }
