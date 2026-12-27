"""Physics-informed message-passing GNN surrogate for AC power flow and fast N-1 screening."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field

from grid_factory.core.schema import GridModel, ObservationBundle, SnapshotObservation
from grid_factory.physics.power_flow import apply_dlr_to_grid
from grid_factory.physics.security import _find_true_bridges_multigraph
from grid_factory.surrogate.graph_data import (
    BranchPhysics,
    GridGraphData,
    SurrogateSample,
    compute_ac_physics_torch,
    encode_grid_to_graph,
)
from grid_factory.twin_lab.evaluator import _scale_grid_to_zone_totals


class PIGNNConfig(BaseModel):
    hidden_dim: int = Field(default=64, ge=8)
    num_layers: int = Field(default=4, ge=1)
    dropout: float = Field(default=0.0, ge=0.0, le=0.5)
    lr: float = Field(default=3e-3, gt=0.0)
    weight_decay: float = Field(default=1e-4, ge=0.0)
    epochs: int = Field(default=45, ge=1)
    lambda_phys_p: float = Field(default=0.25, ge=0.0)
    lambda_phys_q: float = Field(default=0.25, ge=0.0)
    lambda_flow: float = Field(default=0.5, ge=0.0)
    lambda_loss: float = Field(default=0.2, ge=0.0)
    grad_clip: float = Field(default=2.0, gt=0.0)
    seed: int = 42


class SurrogateTrainReport(BaseModel):
    n_train: int
    n_val: int
    epochs: int
    initial_loss: float
    final_loss: float
    initial_phys_loss: float
    final_phys_loss: float
    val_vm_mae_pu: float
    val_flow_mae_mw: float
    val_loss_mape_pct: float
    train_time_s: float


class SurrogatePFResult(BaseModel):
    bus_vm_pu: dict[int, float] = Field(default_factory=dict)
    bus_va_deg: dict[int, float] = Field(default_factory=dict)
    line_p_from_mw: dict[int, float] = Field(default_factory=dict)
    line_q_from_mvar: dict[int, float] = Field(default_factory=dict)
    line_loading_pct: dict[int, float] = Field(default_factory=dict)
    total_loss_p_mw: float = 0.0
    kirchhoff_p_mae_mw: float = 0.0
    kirchhoff_q_mae_mvar: float = 0.0
    inference_time_ms: float = 0.0


class SurrogateN1Ranking(BaseModel):
    branch_key: str
    predicted_max_loading_pct: float
    predicted_min_vm_pu: float
    predicted_severity: float


class SurrogateN1Report(BaseModel):
    n_contingencies: int
    rankings: list[SurrogateN1Ranking] = Field(default_factory=list)
    total_time_ms: float = 0.0


class EdgeConditionedMPBlock(nn.Module):
    """Gated edge-conditioned message-passing layer with sum+mean aggregation and residuals."""

    def __init__(self, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm_h = nn.LayerNorm(hidden_dim)
        self.norm_e = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_bus = h.shape[0]
        if edge_index.numel() == 0:
            zeros = torch.zeros_like(h)
            h_new = self.norm_h(h + self.drop(self.node_mlp(torch.cat([h, zeros, zeros], dim=-1))))
            return h_new, e

        src = edge_index[0]
        dst = edge_index[1]
        msg_in = torch.cat([h[src], h[dst], e], dim=-1)
        m = self.gate_mlp(msg_in) * self.msg_mlp(msg_in)

        agg_sum = torch.zeros(n_bus, h.shape[1], dtype=h.dtype, device=h.device)
        agg_sum = agg_sum.index_add(0, dst, m)
        deg = torch.zeros(n_bus, 1, dtype=h.dtype, device=h.device)
        deg = deg.index_add(0, dst, torch.ones(dst.shape[0], 1, dtype=h.dtype, device=h.device))
        agg_mean = agg_sum / torch.clamp(deg, min=1.0)

        h_new = self.norm_h(h + self.drop(self.node_mlp(torch.cat([h, agg_sum, agg_mean], dim=-1))))
        e_new = self.norm_e(e + self.drop(self.edge_mlp(torch.cat([e, h_new[src], h_new[dst]], dim=-1))))
        return h_new, e_new


class PhysicsInformedGridGNN(nn.Module):
    """Message-passing GNN predicting (vm_pu, va_rad) with hard bus-type constraints and AC physics."""

    def __init__(self, hidden_dim: int = 64, num_layers: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.node_encoder = nn.Sequential(
            nn.Linear(14, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.edge_encoder = nn.Sequential(
            nn.Linear(10, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.blocks = nn.ModuleList([EdgeConditionedMPBlock(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.vm_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.va_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        # Small final-layer init keeps epoch 0 near a physically stable flat start.
        nn.init.normal_(self.vm_head[-1].weight, std=0.02)
        nn.init.zeros_(self.vm_head[-1].bias)
        nn.init.normal_(self.va_head[-1].weight, std=0.02)
        nn.init.zeros_(self.va_head[-1].bias)

    def encode_nodes(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        h = self.node_encoder(node_features)
        e = self.edge_encoder(edge_features)
        for blk in self.blocks:
            h, e = blk(h, edge_index, e)
        return h

    def decode_state(
        self,
        h: torch.Tensor,
        vm_set_pu: torch.Tensor,
        va_set_rad: torch.Tensor,
        slack_mask: torch.Tensor,
        pq_mask: torch.Tensor,
        va_ref: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vm_raw = 1.0 + 0.25 * torch.tanh(self.vm_head(h).squeeze(-1))
        va_raw = va_ref + 0.90 * torch.tanh(self.va_head(h).squeeze(-1))
        vm_pu = torch.where(pq_mask, vm_raw, vm_set_pu)
        va_rad = torch.where(slack_mask, va_set_rad, va_raw)
        return vm_pu, va_rad

    def forward(self, graph: GridGraphData) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        h = self.encode_nodes(graph.node_features, graph.edge_index, graph.edge_features)
        if torch.any(graph.slack_mask):
            va_ref = graph.va_set_rad[graph.slack_mask].mean()
        else:
            va_ref = torch.tensor(0.0, dtype=h.dtype, device=h.device)
        vm_pu, va_rad = self.decode_state(h, graph.vm_set_pu, graph.va_set_rad, graph.slack_mask, graph.pq_mask, va_ref)
        phys = compute_ac_physics_torch(vm_pu, va_rad, graph)
        return vm_pu, va_rad, phys


def _sample_loss(
    model: PhysicsInformedGridGNN,
    sample: SurrogateSample,
    cfg: PIGNNConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    graph = sample.graph
    vm_pred, va_pred, phys = model(graph)
    sn_mva = graph.sn_mva

    loss_vm = F.smooth_l1_loss(vm_pred, sample.target_vm_pu, beta=0.05) * 10.0
    loss_va = F.smooth_l1_loss(va_pred, sample.target_va_rad, beta=0.10) * 5.0

    if sample.target_line_p_from_mw.numel() > 0:
        t_lp_pu = sample.target_line_p_from_mw / sn_mva
        loss_flow = F.smooth_l1_loss(phys["line_p_from_pu"], t_lp_pu, beta=0.15)
    else:
        loss_flow = torch.tensor(0.0, dtype=vm_pred.dtype, device=vm_pred.device)

    t_loss_pu = torch.tensor(sample.target_total_loss_mw / sn_mva, dtype=vm_pred.dtype, device=vm_pred.device)
    loss_tot = F.smooth_l1_loss(phys["total_loss_pu"], t_loss_pu, beta=0.10)

    non_slack = ~graph.slack_mask
    loss_dp = (
        F.smooth_l1_loss(phys["dp_pu"][non_slack], torch.zeros_like(phys["dp_pu"][non_slack]), beta=0.25)
        if torch.any(non_slack)
        else torch.tensor(0.0, dtype=vm_pred.dtype, device=vm_pred.device)
    )
    loss_dq = (
        F.smooth_l1_loss(phys["dq_pu"][graph.pq_mask], torch.zeros_like(phys["dq_pu"][graph.pq_mask]), beta=0.25)
        if torch.any(graph.pq_mask)
        else torch.tensor(0.0, dtype=vm_pred.dtype, device=vm_pred.device)
    )
    phys_loss = cfg.lambda_phys_p * loss_dp + cfg.lambda_phys_q * loss_dq
    total_loss = loss_vm + loss_va + cfg.lambda_flow * loss_flow + cfg.lambda_loss * loss_tot + phys_loss
    return total_loss, phys_loss


@torch.no_grad()
def _evaluate_samples(
    model: PhysicsInformedGridGNN,
    samples: list[SurrogateSample],
) -> tuple[float, float, float]:
    if not samples:
        return 0.0, 0.0, 0.0
    was_training = model.training
    model.eval()
    vm_errs: list[float] = []
    flow_errs: list[float] = []
    loss_mapes: list[float] = []
    for s in samples:
        vm_pred, _va_pred, phys = model(s.graph)
        vm_errs.extend((vm_pred - s.target_vm_pu).abs().tolist())
        if s.target_line_p_from_mw.numel() > 0:
            p_mw = phys["line_p_from_pu"] * s.graph.sn_mva
            flow_errs.extend((p_mw - s.target_line_p_from_mw).abs().tolist())
        pred_loss_mw = float(phys["total_loss_pu"].item() * s.graph.sn_mva)
        loss_mapes.append(abs(pred_loss_mw - s.target_total_loss_mw) / max(abs(s.target_total_loss_mw), 1e-3) * 100.0)
    if was_training:
        model.train()
    return (
        float(np.mean(vm_errs)) if vm_errs else 0.0,
        float(np.mean(flow_errs)) if flow_errs else 0.0,
        float(np.mean(loss_mapes)) if loss_mapes else 0.0,
    )


def train_pi_gnn_surrogate(
    samples: list[SurrogateSample],
    config: PIGNNConfig | None = None,
    val_fraction: float = 0.2,
) -> tuple[PhysicsInformedGridGNN, SurrogateTrainReport]:
    """Train a PhysicsInformedGridGNN on AC PF samples with AdamW and cosine annealing."""
    if not samples:
        raise ValueError("Cannot train PI-GNN surrogate on empty sample list")
    cfg = config or PIGNNConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    indices = np.arange(len(samples))
    rng.shuffle(indices)
    if len(samples) >= 5 and val_fraction > 0.0:
        n_val = max(1, int(round(len(samples) * val_fraction)))
        n_val = min(n_val, len(samples) - 1)
    else:
        n_val = 0
    val_samples = [samples[int(i)] for i in indices[:n_val]]
    train_samples = [samples[int(i)] for i in indices[n_val:]] if n_val > 0 else list(samples)

    model = PhysicsInformedGridGNN(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers, dropout=cfg.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.05)

    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        init_tot_vals = []
        init_phys_vals = []
        for s in train_samples:
            tl, pl = _sample_loss(model, s, cfg)
            init_tot_vals.append(float(tl.item()))
            init_phys_vals.append(float(pl.item()))
        initial_loss = float(np.mean(init_tot_vals))
        initial_phys_loss = float(np.mean(init_phys_vals))

    final_loss = initial_loss
    final_phys_loss = initial_phys_loss
    model.train()
    for _epoch in range(cfg.epochs):
        order = rng.permutation(len(train_samples))
        epoch_tot = []
        epoch_phys = []
        optimizer.zero_grad(set_to_none=True)
        batch_size = min(8, len(train_samples))
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            b_loss = torch.tensor(0.0)
            b_phys = 0.0
            for idx in batch_idx:
                tl, pl = _sample_loss(model, train_samples[int(idx)], cfg)
                b_loss = b_loss + tl / len(batch_idx)
                b_phys += float(pl.item()) / len(batch_idx)
            b_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            epoch_tot.append(float(b_loss.item()))
            epoch_phys.append(b_phys)
        scheduler.step()
        final_loss = float(np.mean(epoch_tot))
        final_phys_loss = float(np.mean(epoch_phys))

    model.eval()
    eval_set = val_samples if val_samples else train_samples
    val_vm_mae, val_flow_mae, val_loss_mape = _evaluate_samples(model, eval_set)
    train_time_s = time.perf_counter() - t0

    return model, SurrogateTrainReport(
        n_train=len(train_samples),
        n_val=len(val_samples),
        epochs=cfg.epochs,
        initial_loss=initial_loss,
        final_loss=final_loss,
        initial_phys_loss=initial_phys_loss,
        final_phys_loss=final_phys_loss,
        val_vm_mae_pu=val_vm_mae,
        val_flow_mae_mw=val_flow_mae,
        val_loss_mape_pct=val_loss_mape,
        train_time_s=float(train_time_s),
    )


def adapt_surrogate_to_observations(
    model: PhysicsInformedGridGNN,
    grid: GridModel,
    observations: ObservationBundle,
    cal_steps: list[int] | None = None,
    epochs: int = 25,
    lr: float = 1e-3,
    lambda_phys: float = 0.35,
) -> dict[str, float]:
    """Semi-supervised adaptation using only public observations and full-grid Kirchhoff laws."""
    if cal_steps is not None:
        step_set = set(cal_steps)
        snaps = [s for s in observations.snapshots if s.step_index in step_set]
    else:
        snaps = list(observations.snapshots)
    if not snaps:
        return {"initial_obs_loss": 0.0, "final_obs_loss": 0.0, "initial_phys_loss": 0.0, "final_phys_loss": 0.0, "n_steps": 0.0}

    bus_map = grid.bus_map()
    zones = grid.zones()
    zone_to_idx = {z: i for i, z in enumerate(zones)}

    # Pre-encode graphs without leaking observed_bus_vm_pu into node inputs.
    encoded: list[tuple[SnapshotObservation, GridGraphData, torch.Tensor, torch.Tensor]] = []
    for snap in snaps:
        g_step = _scale_grid_to_zone_totals(grid, snap.zone_load_p_mw, snap.zone_load_q_mvar, snap.zone_gen_p_mw)
        out_set = set(snap.outaged_lines)
        for ln in g_step.lines:
            if ln.line_id in out_set:
                ln.in_service = False
        g_eff = apply_dlr_to_grid(g_step, ambient_temp_c=snap.ambient_temp_c, wind_speed_ms=snap.wind_speed_ms)
        graph = encode_grid_to_graph(g_eff, observation=None)
        bp = graph.branch_physics
        br_z_u = torch.tensor([zone_to_idx[bus_map[graph.bus_ids[int(u)]].zone] for u in bp.from_idx.tolist()], dtype=torch.long)
        br_z_v = torch.tensor([zone_to_idx[bus_map[graph.bus_ids[int(v)]].zone] for v in bp.to_idx.tolist()], dtype=torch.long)
        encoded.append((snap, graph, br_z_u, br_z_v))

    def _obs_phys_loss(
        snap: SnapshotObservation,
        graph: GridGraphData,
        br_z_u: torch.Tensor,
        br_z_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vm_pred, _va_pred, phys = model(graph)
        sn_mva = graph.sn_mva
        obs_terms: list[torch.Tensor] = []

        # Observed bus voltages.
        vm_idx = []
        vm_tgt = []
        for bid, v_obs in snap.observed_bus_vm_pu.items():
            if bid in graph.bus_id_to_idx:
                vm_idx.append(graph.bus_id_to_idx[bid])
                vm_tgt.append(v_obs)
        if vm_idx:
            idx_t = torch.tensor(vm_idx, dtype=torch.long)
            tgt_t = torch.tensor(vm_tgt, dtype=vm_pred.dtype)
            obs_terms.append(F.smooth_l1_loss(vm_pred[idx_t], tgt_t, beta=0.05) * 10.0)

        # Observed line active flows.
        line_id_to_pos = {lid: pos for pos, lid in enumerate(graph.branch_physics.line_ids)}
        p_idx = []
        p_tgt = []
        for lid, p_obs in snap.observed_line_p_from_mw.items():
            if lid in line_id_to_pos:
                p_idx.append(line_id_to_pos[lid])
                p_tgt.append(p_obs / sn_mva)
        if p_idx:
            idx_t = torch.tensor(p_idx, dtype=torch.long)
            tgt_t = torch.tensor(p_tgt, dtype=vm_pred.dtype)
            obs_terms.append(F.smooth_l1_loss(phys["line_p_from_pu"][idx_t], tgt_t, beta=0.15))

        # Reported zonal losses.
        if snap.zone_reported_loss_mw and zones and br_z_u.numel() > 0:
            z_loss_pred = torch.zeros(len(zones), dtype=vm_pred.dtype)
            half_loss = 0.5 * phys["branch_loss_p_pu"]
            z_loss_pred = z_loss_pred.index_add(0, br_z_u, half_loss).index_add(0, br_z_v, half_loss)
            z_idx = []
            z_tgt = []
            for z, l_obs in snap.zone_reported_loss_mw.items():
                if z in zone_to_idx:
                    z_idx.append(zone_to_idx[z])
                    z_tgt.append(l_obs / sn_mva)
            if z_idx:
                obs_terms.append(
                    F.smooth_l1_loss(
                        z_loss_pred[torch.tensor(z_idx, dtype=torch.long)],
                        torch.tensor(z_tgt, dtype=vm_pred.dtype),
                        beta=0.10,
                    )
                    * 0.5
                )

        obs_loss = torch.stack(obs_terms).mean() if obs_terms else torch.tensor(0.0, dtype=vm_pred.dtype)
        non_slack = ~graph.slack_mask
        dp_l = (
            F.smooth_l1_loss(phys["dp_pu"][non_slack], torch.zeros_like(phys["dp_pu"][non_slack]), beta=0.25)
            if torch.any(non_slack)
            else torch.tensor(0.0, dtype=vm_pred.dtype)
        )
        dq_l = (
            F.smooth_l1_loss(phys["dq_pu"][graph.pq_mask], torch.zeros_like(phys["dq_pu"][graph.pq_mask]), beta=0.25)
            if torch.any(graph.pq_mask)
            else torch.tensor(0.0, dtype=vm_pred.dtype)
        )
        phys_loss = 0.5 * (dp_l + dq_l)
        return obs_loss, phys_loss

    model.eval()
    with torch.no_grad():
        init_obs_vals, init_phys_vals = zip(*[_obs_phys_loss(s, g, zu, zv) for s, g, zu, zv in encoded])
        init_obs = float(np.mean([float(x.item()) for x in init_obs_vals]))
        init_phys = float(np.mean([float(x.item()) for x in init_phys_vals]))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    final_obs = init_obs
    final_phys = init_phys
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        tot = torch.tensor(0.0)
        o_sum = 0.0
        p_sum = 0.0
        for s, g, zu, zv in encoded:
            ol, pl = _obs_phys_loss(s, g, zu, zv)
            tot = tot + (ol + lambda_phys * pl) / len(encoded)
            o_sum += float(ol.item()) / len(encoded)
            p_sum += float(pl.item()) / len(encoded)
        tot.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        final_obs = o_sum
        final_phys = p_sum

    model.eval()
    return {
        "initial_obs_loss": init_obs,
        "final_obs_loss": final_obs,
        "initial_phys_loss": init_phys,
        "final_phys_loss": final_phys,
        "n_steps": float(len(encoded)),
    }


@torch.no_grad()
def predict_surrogate_power_flow(
    model: PhysicsInformedGridGNN,
    grid: GridModel,
    ambient_temp_c: float = 20.0,
    wind_speed_ms: float = 2.0,
    observation: SnapshotObservation | None = None,
) -> SurrogatePFResult:
    """Run fast AC PF inference using a trained PI-GNN surrogate."""
    model.eval()
    t0 = time.perf_counter()
    if abs(ambient_temp_c - 20.0) > 1e-6 or abs(wind_speed_ms - 2.0) > 1e-6:
        g_eff = apply_dlr_to_grid(grid, ambient_temp_c=ambient_temp_c, wind_speed_ms=wind_speed_ms)
    else:
        g_eff = grid
    graph = encode_grid_to_graph(g_eff, observation=None)
    vm_pu, va_rad, phys = model(graph)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    sn_mva = graph.sn_mva
    vm_list = vm_pu.tolist()
    va_deg_list = torch.rad2deg(va_rad).tolist()
    bus_vm = {bid: float(vm_list[i]) for i, bid in enumerate(graph.bus_ids)}
    bus_va = {bid: float(va_deg_list[i]) for i, bid in enumerate(graph.bus_ids)}

    lp_mw = (phys["line_p_from_pu"] * sn_mva).tolist()
    lq_mvar = (phys["line_q_from_pu"] * sn_mva).tolist()
    load_pct = phys["line_loading_pct"].tolist()
    line_ids = graph.branch_physics.line_ids
    line_p = {lid: float(lp_mw[i]) for i, lid in enumerate(line_ids)}
    line_q = {lid: float(lq_mvar[i]) for i, lid in enumerate(line_ids)}
    line_loading = {lid: float(load_pct[i]) for i, lid in enumerate(line_ids)}

    non_slack = ~graph.slack_mask
    kp = float(phys["dp_pu"][non_slack].abs().mean().item() * sn_mva) if torch.any(non_slack) else 0.0
    kq = float(phys["dq_pu"][graph.pq_mask].abs().mean().item() * sn_mva) if torch.any(graph.pq_mask) else 0.0
    _ = observation  # Accepted for API compatibility; kept out of input features to prevent leakage.

    return SurrogatePFResult(
        bus_vm_pu=bus_vm,
        bus_va_deg=bus_va,
        line_p_from_mw=line_p,
        line_q_from_mvar=line_q,
        line_loading_pct=line_loading,
        total_loss_p_mw=float(phys["total_loss_pu"].item() * sn_mva),
        kirchhoff_p_mae_mw=kp,
        kirchhoff_q_mae_mvar=kq,
        inference_time_ms=float(elapsed_ms),
    )


@torch.no_grad()
def screen_n1_with_surrogate(
    model: PhysicsInformedGridGNN,
    grid: GridModel,
    top_k: int = 15,
) -> SurrogateN1Report:
    """Batch-screen all non-bridge single-line N-1 contingencies in one GNN forward pass."""
    model.eval()
    t0 = time.perf_counter()
    bridge_keys = _find_true_bridges_multigraph(grid)
    base_graph = encode_grid_to_graph(grid)
    bp = base_graph.branch_physics
    n_bus = len(base_graph.bus_ids)
    n_br = int(bp.from_idx.numel())
    n_dir = int(base_graph.edge_index.shape[1])

    outage_line_ids = [
        ln.line_id
        for ln in grid.lines
        if ln.in_service and f"line:{ln.line_id}" not in bridge_keys and ln.line_id in base_graph.line_edge_positions
    ]
    if not outage_line_ids:
        return SurrogateN1Report(n_contingencies=0, rankings=[], total_time_ms=(time.perf_counter() - t0) * 1000.0)

    # Map line_id -> index in branch_physics.
    br_pos_by_line = {bid: pos for pos, (bt, bid) in enumerate(zip(bp.branch_types, bp.branch_ids)) if bt == "line"}
    k_cont = len(outage_line_ids)

    # Build a single disjoint-union graph across all N-1 contingencies.
    nf_batch = base_graph.node_features.repeat(k_cont, 1)
    vm_set_batch = base_graph.vm_set_pu.repeat(k_cont)
    va_set_batch = base_graph.va_set_rad.repeat(k_cont)
    slack_batch = base_graph.slack_mask.repeat(k_cont)
    pq_batch = base_graph.pq_mask.repeat(k_cont)

    ei_chunks: list[torch.Tensor] = []
    ef_chunks: list[torch.Tensor] = []
    br_u_chunks: list[torch.Tensor] = []
    br_v_chunks: list[torch.Tensor] = []
    br_keep_indices: list[torch.Tensor] = []
    br_cont_idx_chunks: list[torch.Tensor] = []
    line_mask_chunks: list[torch.Tensor] = []

    base_va_ref = (
        base_graph.va_set_rad[base_graph.slack_mask].mean()
        if torch.any(base_graph.slack_mask)
        else torch.tensor(0.0, dtype=base_graph.node_features.dtype)
    )
    all_edge_idx = torch.arange(n_dir, dtype=torch.long)
    all_br_idx = torch.arange(n_br, dtype=torch.long)

    for c_i, lid in enumerate(outage_line_ids):
        offset = c_i * n_bus
        fwd_pos, rev_pos = base_graph.line_edge_positions[lid]
        e_keep = (all_edge_idx != fwd_pos) & (all_edge_idx != rev_pos)
        ei_chunks.append(base_graph.edge_index[:, e_keep] + offset)
        ef_chunks.append(base_graph.edge_features[e_keep])

        br_out = br_pos_by_line[lid]
        b_keep = all_br_idx != br_out
        br_u_chunks.append(bp.from_idx[b_keep] + offset)
        br_v_chunks.append(bp.to_idx[b_keep] + offset)
        kept = all_br_idx[b_keep]
        br_keep_indices.append(kept)
        br_cont_idx_chunks.append(torch.full((kept.numel(),), c_i, dtype=torch.long))
        line_mask_chunks.append(bp.line_mask[b_keep])

    ei_batch = torch.cat(ei_chunks, dim=1)
    ef_batch = torch.cat(ef_chunks, dim=0)
    h_batch = model.encode_nodes(nf_batch, ei_batch, ef_batch)
    vm_batch, va_batch = model.decode_state(h_batch, vm_set_batch, va_set_batch, slack_batch, pq_batch, base_va_ref)

    u_b = torch.cat(br_u_chunks, dim=0)
    v_b = torch.cat(br_v_chunks, dim=0)
    k_idx = torch.cat(br_keep_indices, dim=0)
    cont_idx = torch.cat(br_cont_idx_chunks, dim=0)
    lm_b = torch.cat(line_mask_chunks, dim=0)

    vi = vm_batch[u_b]
    vj = vm_batch[v_b]
    t = bp.tap_ratio[k_idx]
    g_s = bp.g_series_pu[k_idx]
    b_s = bp.b_series_pu[k_idx]
    dtheta = va_batch[u_b] - va_batch[v_b] - bp.shift_rad[k_idx]
    cos_dt = torch.cos(dtheta)
    sin_dt = torch.sin(dtheta)

    p_f = (vi * vi / (t * t)) * (g_s + bp.g_shunt_from_pu[k_idx]) - (vi * vj / t) * (g_s * cos_dt + b_s * sin_dt)
    q_f = -(vi * vi / (t * t)) * (b_s + bp.b_shunt_from_pu[k_idx]) - (vi * vj / t) * (g_s * sin_dt - b_s * cos_dt)
    p_t = (vj * vj) * (g_s + bp.g_shunt_to_pu[k_idx]) - (vi * vj / t) * (g_s * cos_dt - b_s * sin_dt)
    q_t = -(vj * vj) * (b_s + bp.b_shunt_to_pu[k_idx]) + (vi * vj / t) * (g_s * sin_dt + b_s * cos_dt)
    s_max = torch.maximum(
        torch.sqrt(torch.clamp(p_f * p_f + q_f * q_f, min=1e-12)),
        torch.sqrt(torch.clamp(p_t * p_t + q_t * q_t, min=1e-12)),
    )
    loading_all = (s_max / torch.clamp(bp.max_s_pu[k_idx], min=1e-4)) * 100.0
    # Refine loading % on lines using current-based pandapower formula.
    line_ids_by_br = {pos: i for i, pos in enumerate(torch.nonzero(bp.line_mask, as_tuple=False).squeeze(-1).tolist())}
    if torch.any(lm_b):
        line_br_pos = k_idx[lm_b]
        vn_pos = torch.tensor([line_ids_by_br[int(p)] for p in line_br_pos.tolist()], dtype=torch.long)
        s_f_l = torch.sqrt(torch.clamp(p_f[lm_b] ** 2 + q_f[lm_b] ** 2, min=1e-12))
        s_t_l = torch.sqrt(torch.clamp(p_t[lm_b] ** 2 + q_t[lm_b] ** 2, min=1e-12))
        i_f = (s_f_l * base_graph.sn_mva) / torch.clamp(
            math.sqrt(3.0) * bp.line_vn_from_kv[vn_pos] * torch.clamp(vi[lm_b], min=0.1), min=1e-6
        )
        i_t = (s_t_l * base_graph.sn_mva) / torch.clamp(
            math.sqrt(3.0) * bp.line_vn_from_kv[vn_pos] * torch.clamp(vj[lm_b], min=0.1), min=1e-6
        )
        loading_all = loading_all.clone()
        loading_all[lm_b] = (
            torch.maximum(i_f, i_t) / torch.clamp(bp.line_max_i_ka[vn_pos] * bp.line_df_parallel[vn_pos], min=1e-6)
        ) * 100.0

    vm_grid = vm_batch.view(k_cont, n_bus)
    cont_np = cont_idx.numpy()
    load_np = loading_all.numpy()
    min_vms = vm_grid.min(dim=1).values.numpy()

    max_load_by_c = np.zeros(k_cont, dtype=float)
    np.maximum.at(max_load_by_c, cont_np, load_np)

    rankings: list[SurrogateN1Ranking] = []
    for c_i, lid in enumerate(outage_line_ids):
        max_l = float(max_load_by_c[c_i])
        min_v = float(min_vms[c_i])
        sev = max(0.0, max_l - 100.0) + 200.0 * max(0.0, 0.95 - min_v) + 0.1 * max_l
        rankings.append(
            SurrogateN1Ranking(
                branch_key=f"line:{lid}",
                predicted_max_loading_pct=max_l,
                predicted_min_vm_pu=min_v,
                predicted_severity=float(sev),
            )
        )

    rankings.sort(key=lambda r: r.predicted_severity, reverse=True)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return SurrogateN1Report(
        n_contingencies=k_cont,
        rankings=rankings[:top_k] if top_k > 0 else rankings,
        total_time_ms=float(total_ms),
    )


def save_pi_gnn(model: PhysicsInformedGridGNN, config: PIGNNConfig, path: str | Path) -> None:
    """Save PI-GNN weights and config safely as a CPU checkpoint."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": config.model_dump(),
            "arch": {
                "hidden_dim": model.hidden_dim,
                "num_layers": model.num_layers,
                "dropout": model.dropout,
            },
        },
        p,
    )


def load_pi_gnn(path: str | Path) -> tuple[PhysicsInformedGridGNN, PIGNNConfig]:
    """Load a PI-GNN checkpoint safely with `weights_only=True`."""
    ckpt: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = PIGNNConfig.model_validate(ckpt["config"])
    arch = ckpt["arch"]
    model = PhysicsInformedGridGNN(
        hidden_dim=int(arch["hidden_dim"]),
        num_layers=int(arch["num_layers"]),
        dropout=float(arch["dropout"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, cfg
