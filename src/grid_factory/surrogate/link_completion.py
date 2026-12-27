"""GNN hidden-link & parameter completion with strictly self-supervised training and physics gating."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandapower as pp
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field

from grid_factory.core.adapters import to_pandapower, use_numba
from grid_factory.core.priors import compute_dlr_adjustments, nearest_voltage_prior
from grid_factory.core.schema import GridModel, LineSpec, ObservationBundle, Provenance, SnapshotObservation
from grid_factory.inference.calibration import _select_diverse_snapshots
from grid_factory.physics.power_flow import PowerFlowResult, run_ac_power_flow
from grid_factory.physics.security import _find_true_bridges_multigraph
from grid_factory.surrogate.graph_data import encode_grid_to_graph
from grid_factory.surrogate.pi_gnn import EdgeConditionedMPBlock


class LinkCompletionConfig(BaseModel):
    hidden_dim: int = Field(default=48, ge=8)
    num_layers: int = Field(default=3, ge=1)
    epochs: int = Field(default=35, ge=1)
    lr: float = Field(default=3e-3, gt=0.0)
    n_mask_trials_per_grid: int = Field(default=12, ge=1)
    mask_fraction: float = Field(default=0.15, gt=0.0, le=0.5)
    min_hops: int = Field(default=2, ge=2)
    max_hops: int = Field(default=4, ge=2)
    top_k_candidates: int = Field(default=8, ge=1)
    max_accept: int = Field(default=3, ge=0)
    min_prob_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    seed: int = 42


class CandidateLinkPrediction(BaseModel):
    from_bus: int
    to_bus: int
    probability: float
    predicted_r_ohm_per_km: float
    predicted_x_ohm_per_km: float
    predicted_length_km: float
    hops: int
    accepted: bool = False
    obs_cost_delta: float = 0.0


class LinkCompletionReport(BaseModel):
    n_candidates_scored: int
    top_predictions: list[CandidateLinkPrediction] = Field(default_factory=list)
    accepted_lines: list[LineSpec] = Field(default_factory=list)
    initial_obs_cost: float
    final_obs_cost: float
    completed_grid: GridModel


@dataclass
class CandidatePairSet:
    pairs: list[tuple[int, int]]
    u_idx: torch.Tensor
    v_idx: torch.Tensor
    pair_scalars: torch.Tensor
    hops: list[int]


def _reference_line_params(grid: GridModel, vn_kv: float) -> tuple[float, float, float, float, float]:
    """Return (r_ohm_per_km, x_ohm_per_km, c_nf_per_km, max_i_ka, length_km) reference for `vn_kv`."""
    bus_map = grid.bus_map()
    same_cls = [
        ln
        for ln in grid.lines
        if ln.in_service
        and ln.from_bus in bus_map
        and abs(bus_map[ln.from_bus].vn_kv - vn_kv) / max(vn_kv, 1e-6) <= 0.05
        and ln.x_ohm_per_km != 0.0
    ]
    prior = nearest_voltage_prior(vn_kv)
    if vn_kv < 10.0 and same_cls:
        return (
            max(float(np.median([el.r_ohm_per_km for el in same_cls])), 1e-5),
            max(float(np.median([abs(el.x_ohm_per_km) for el in same_cls])), 1e-4),
            max(float(np.median([el.c_nf_per_km for el in same_cls])), 0.0),
            max(float(np.median([el.max_i_ka for el in same_cls])), 1e-3),
            max(float(np.median([el.length_km for el in same_cls])), 0.1),
        )
    length_km = float(np.median([el.length_km for el in same_cls])) if same_cls else 40.0
    return (
        max(prior.r_ohm_per_km, 1e-5),
        max(prior.x_ohm_per_km, 1e-4),
        max(prior.c_nf_per_km, 0.0),
        max(prior.max_i_ka, 1e-3),
        max(length_km, 0.1),
    )


def extract_candidate_pairs(
    grid: GridModel,
    base_pf: PowerFlowResult | None = None,
    zone_residual_stats: dict[str, float] | None = None,
    min_hops: int = 2,
    max_hops: int = 4,
    bus_id_to_idx: dict[int, int] | None = None,
) -> CandidatePairSet:
    """Extract same-voltage non-adjacent candidate bus pairs with structural and physical features."""
    bus_map = grid.bus_map()
    id_to_idx = bus_id_to_idx or {b.bus_id: i for i, b in enumerate(sorted(grid.buses, key=lambda x: x.bus_id))}
    g_nx = grid.to_networkx(include_out_of_service=False, multigraph=False)

    # Edge max loading lookup for shortest-path congestion signal.
    edge_load: dict[tuple[int, int], float] = {}
    if base_pf is not None and base_pf.converged:
        for ln in grid.lines:
            if not ln.in_service:
                continue
            key = (min(ln.from_bus, ln.to_bus), max(ln.from_bus, ln.to_bus))
            edge_load[key] = max(edge_load.get(key, 0.0), float(base_pf.line_loading_pct.get(ln.line_id, 0.0)))
        for tr in grid.transformers:
            if not tr.in_service:
                continue
            key = (min(tr.hv_bus, tr.lv_bus), max(tr.hv_bus, tr.lv_bus))
            edge_load[key] = max(edge_load.get(key, 0.0), float(base_pf.trafo_loading_pct.get(tr.trafo_id, 0.0)))

    nodes = sorted(g_nx.nodes())
    all_paths = dict(nx.all_pairs_shortest_path(g_nx, cutoff=max_hops))
    neighbors = {u: set(g_nx.neighbors(u)) for u in nodes}
    degrees = {u: len(neighbors[u]) for u in nodes}

    pairs: list[tuple[int, int]] = []
    u_list: list[int] = []
    v_list: list[int] = []
    feats: list[list[float]] = []
    hops_list: list[int] = []

    z_res = zone_residual_stats or {}
    pf_ok = base_pf is not None and base_pf.converged

    for i, u in enumerate(nodes):
        bu = bus_map[u]
        sp_u = all_paths.get(u, {})
        for v in nodes[i + 1 :]:
            path = sp_u.get(v)
            if path is None:
                continue
            hops = len(path) - 1
            if hops < min_hops or hops > max_hops:
                continue
            bv = bus_map[v]
            if abs(bu.vn_kv - bv.vn_kv) / max(bu.vn_kv, bv.vn_kv) > 0.05:
                continue
            if g_nx.has_edge(u, v):
                continue

            common = neighbors[u] & neighbors[v]
            n_common = len(common)
            aa = sum(1.0 / max(math.log(max(degrees[w], 2)), 1e-6) for w in common)

            if bu.x_coord is not None and bu.y_coord is not None and bv.x_coord is not None and bv.y_coord is not None:
                dist = math.hypot(bu.x_coord - bv.x_coord, bu.y_coord - bv.y_coord)
            else:
                dist = 1.0
            same_zone = 1.0 if bu.zone == bv.zone else 0.0

            if pf_ok and base_pf is not None:
                d_vm = abs(base_pf.bus_vm_pu.get(u, 1.0) - base_pf.bus_vm_pu.get(v, 1.0)) * 10.0
                d_va = abs(base_pf.bus_va_deg.get(u, 0.0) - base_pf.bus_va_deg.get(v, 0.0)) / 15.0
                path_loads = [
                    edge_load.get((min(path[k], path[k + 1]), max(path[k], path[k + 1])), 0.0)
                    for k in range(hops)
                ]
                max_sp_load = max(path_loads, default=0.0) / 100.0
            else:
                d_vm = 0.0
                d_va = 0.0
                max_sp_load = 0.0

            mean_res = 0.5 * (z_res.get(bu.zone, 0.0) + z_res.get(bv.zone, 0.0))

            pairs.append((u, v))
            u_list.append(id_to_idx[u])
            v_list.append(id_to_idx[v])
            hops_list.append(hops)
            feats.append(
                [
                    1.0 / hops,
                    n_common / 5.0,
                    aa / 3.0,
                    math.exp(-dist * 2.5),
                    same_zone,
                    min(d_vm, 5.0),
                    min(d_va, 5.0),
                    min(max_sp_load, 3.0),
                    min(mean_res, 5.0),
                ]
            )

    if not pairs:
        return CandidatePairSet(
            pairs=[],
            u_idx=torch.zeros(0, dtype=torch.long),
            v_idx=torch.zeros(0, dtype=torch.long),
            pair_scalars=torch.zeros((0, 9), dtype=torch.float32),
            hops=[],
        )

    return CandidatePairSet(
        pairs=pairs,
        u_idx=torch.tensor(u_list, dtype=torch.long),
        v_idx=torch.tensor(v_list, dtype=torch.long),
        pair_scalars=torch.tensor(feats, dtype=torch.float32),
        hops=hops_list,
    )


class HiddenLinkGNN(nn.Module):
    """3-layer GNN encoder with symmetric pair scorer predicting existence and (log_r, log_x) delta."""

    def __init__(self, hidden_dim: int = 48, num_layers: int = 3) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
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
        self.blocks = nn.ModuleList([EdgeConditionedMPBlock(hidden_dim, dropout=0.0) for _ in range(num_layers)])
        self.pair_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim + 9, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
        )
        self.link_head = nn.Linear(hidden_dim // 2, 1)
        self.param_head = nn.Linear(hidden_dim // 2, 2)

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
        u_idx: torch.Tensor,
        v_idx: torch.Tensor,
        pair_scalars: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.node_encoder(node_features)
        e = self.edge_encoder(edge_features)
        for blk in self.blocks:
            h, e = blk(h, edge_index, e)
        if u_idx.numel() == 0:
            return torch.zeros(0, dtype=h.dtype, device=h.device), torch.zeros((0, 2), dtype=h.dtype, device=h.device)
        hu = h[u_idx]
        hv = h[v_idx]
        pair_in = torch.cat([hu + hv, (hu - hv).abs(), hu * hv, pair_scalars], dim=-1)
        z = self.pair_mlp(pair_in)
        logits = self.link_head(z).squeeze(-1)
        param_delta = 1.5 * torch.tanh(self.param_head(z))
        return logits, param_delta


def _build_self_supervised_examples(
    training_grids: list[GridModel],
    cfg: LinkCompletionConfig,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, CandidatePairSet, torch.Tensor, torch.Tensor, torch.Tensor]]:
    rng = np.random.default_rng(cfg.seed)
    examples = []

    for base_grid in training_grids:
        bus_map = base_grid.bus_map()
        for _ in range(cfg.n_mask_trials_per_grid):
            degraded = base_grid.clone()
            bridge_keys = _find_true_bridges_multigraph(degraded)
            candidates = [
                ln.line_id
                for ln in degraded.lines
                if ln.in_service and f"line:{ln.line_id}" not in bridge_keys
            ]
            if not candidates:
                continue
            rng.shuffle(candidates)
            n_drop = max(1, int(round(cfg.mask_fraction * len(degraded.lines))))

            removed_map: dict[tuple[int, int], tuple[float, float]] = {}
            removed_ids: set[int] = set()
            for lid in candidates:
                if len(removed_ids) >= n_drop:
                    break
                ln_obj = next(ln for ln in degraded.lines if ln.line_id == lid)
                u, v = ln_obj.from_bus, ln_obj.to_bus
                # Ensure removing line keeps graph connected and doesn't leave parallel edge (so pair is truly hidden).
                if degraded.to_networkx(include_out_of_service=False, multigraph=True).number_of_edges(u, v) > 1:
                    continue
                ln_obj.in_service = False
                if not nx.is_connected(degraded.to_networkx(include_out_of_service=False, multigraph=False)):
                    ln_obj.in_service = True
                    continue
                removed_ids.add(lid)
                pair = (min(u, v), max(u, v))
                r_ref, x_ref, _c, _i, _len = _reference_line_params(base_grid, bus_map[u].vn_kv)
                lr = float(np.clip(math.log(max(ln_obj.r_ohm_per_km, 1e-6) / max(r_ref, 1e-6)), -1.5, 1.5))
                lx = float(np.clip(math.log(max(abs(ln_obj.x_ohm_per_km), 1e-6) / max(x_ref, 1e-6)), -1.5, 1.5))
                removed_map[pair] = (lr, lx)

            if not removed_ids:
                continue
            degraded.lines = [ln for ln in degraded.lines if ln.line_id not in removed_ids]
            pf = run_ac_power_flow(degraded)
            if not pf.converged:
                continue
            graph = encode_grid_to_graph(degraded)
            cset = extract_candidate_pairs(
                degraded,
                base_pf=pf,
                min_hops=cfg.min_hops,
                max_hops=cfg.max_hops,
                bus_id_to_idx=graph.bus_id_to_idx,
            )
            if not cset.pairs:
                continue
            labels = np.array([1.0 if p in removed_map else 0.0 for p in cset.pairs], dtype=np.float32)
            if labels.sum() == 0.0:
                continue
            p_tgt = np.zeros((len(cset.pairs), 2), dtype=np.float32)
            for idx, p in enumerate(cset.pairs):
                if p in removed_map:
                    p_tgt[idx, 0], p_tgt[idx, 1] = removed_map[p]
            pos_mask = labels > 0.5
            examples.append(
                (
                    graph.node_features,
                    graph.edge_index,
                    graph.edge_features,
                    cset,
                    torch.tensor(labels, dtype=torch.float32),
                    torch.tensor(p_tgt, dtype=torch.float32),
                    torch.tensor(pos_mask, dtype=torch.bool),
                )
            )
    return examples


def train_link_predictor(
    training_grids: list[GridModel],
    config: LinkCompletionConfig | None = None,
) -> HiddenLinkGNN:
    """Train HiddenLinkGNN strictly self-supervised by masking non-bridge lines on `training_grids`."""
    if not training_grids:
        raise ValueError("training_grids must not be empty")
    cfg = config or LinkCompletionConfig()
    torch.manual_seed(cfg.seed)

    examples = _build_self_supervised_examples(training_grids, cfg)
    model = HiddenLinkGNN(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers)
    if not examples:
        model.eval()
        return model

    n_pos = sum(float(ex[4].sum().item()) for ex in examples)
    n_neg = sum(float(ex[4].numel() - ex[4].sum().item()) for ex in examples)
    pos_weight = torch.tensor([min(max(n_neg / max(n_pos, 1.0), 1.0), 12.0)], dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 0.1)

    rng = np.random.default_rng(cfg.seed)
    model.train()
    for _epoch in range(cfg.epochs):
        order = rng.permutation(len(examples))
        for start in range(0, len(order), 4):
            batch_idx = order[start : start + 4]
            optimizer.zero_grad(set_to_none=True)
            loss_acc = torch.tensor(0.0)
            for idx in batch_idx:
                nf, ei, ef, cset, labels, p_tgt, pos_mask = examples[int(idx)]
                logits, p_delta = model(nf, ei, ef, cset.u_idx, cset.v_idx, cset.pair_scalars)
                cls_loss = bce(logits, labels)
                if torch.any(pos_mask):
                    reg_loss = F.smooth_l1_loss(p_delta[pos_mask], p_tgt[pos_mask], beta=0.3)
                else:
                    reg_loss = torch.tensor(0.0)
                loss_acc = loss_acc + (cls_loss + 0.3 * reg_loss) / len(batch_idx)
            loss_acc.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    return model


def _eval_obs_mismatch(
    candidate_grid: GridModel,
    cal_snaps: list[SnapshotObservation],
) -> tuple[bool, float]:
    """Evaluate public-observation mismatch reusing one pandapowerNet across calibration snapshots."""
    if not cal_snaps:
        return True, 0.0
    bus_map = candidate_grid.bus_map()
    zones = candidate_grid.zones()

    all_p_obs = [abs(v) for s in cal_snaps for v in s.observed_line_p_from_mw.values()]
    flow_scale = max(float(np.median(all_p_obs)) if all_p_obs else 20.0, 15.0)
    vm_scale = 0.015
    all_l_obs = [abs(v) for s in cal_snaps for v in s.zone_reported_loss_mw.values()]
    loss_scale = max(0.20 * (float(np.median(all_l_obs)) if all_l_obs else 10.0), 1.5)

    net = to_pandapower(candidate_grid)
    line_pos = {int(lid): pos for pos, lid in enumerate(net.line.index.to_numpy())}
    base_r = net.line["r_ohm_per_km"].to_numpy(copy=True)
    base_i = net.line["max_i_ka"].to_numpy(copy=True)
    base_ins = net.line["in_service"].to_numpy(copy=True)
    line_zf = [bus_map[int(b)].zone for b in net.line["from_bus"]]
    line_zt = [bus_map[int(b)].zone for b in net.line["to_bus"]]
    tr_zh = [bus_map[int(b)].zone for b in net.trafo["hv_bus"]] if len(net.trafo) > 0 else []
    tr_zl = [bus_map[int(b)].zone for b in net.trafo["lv_bus"]] if len(net.trafo) > 0 else []

    base_lp = net.load["p_mw"].to_numpy(copy=True) if len(net.load) > 0 else np.array([])
    base_lq = net.load["q_mvar"].to_numpy(copy=True) if len(net.load) > 0 else np.array([])
    load_zones = np.array([bus_map[int(b)].zone for b in net.load["bus"]], dtype=object) if len(net.load) > 0 else np.array([], dtype=object)
    load_masks = {z: (load_zones == z) for z in zones}
    load_base_p = {z: float(np.sum(base_lp[m])) for z, m in load_masks.items()}
    load_base_q = {z: float(np.sum(base_lq[m])) for z, m in load_masks.items()}

    base_gp = net.gen["p_mw"].to_numpy(copy=True) if len(net.gen) > 0 else np.array([])
    base_gmin = net.gen["min_p_mw"].to_numpy(copy=True) if len(net.gen) > 0 else np.array([])
    base_gmax = net.gen["max_p_mw"].to_numpy(copy=True) if len(net.gen) > 0 else np.array([])
    gen_zones = [bus_map[int(b)].zone for b in net.gen["bus"]] if len(net.gen) > 0 else []
    gen_slack = net.gen["slack"].to_numpy(dtype=bool, copy=True) if len(net.gen) > 0 else np.array([], dtype=bool)
    gen_base_p = {z: 0.0 for z in zones}
    for g in candidate_grid.generators:
        if g.in_service and g.bus in bus_map:
            gen_base_p[bus_map[g.bus].zone] += max(g.p_mw, 0.0)

    res_sq = 0.0
    for snap in cal_snaps:
        r_adj = np.array(
            [compute_dlr_adjustments(max(base_r[p], 1e-6), max(base_i[p], 1e-4), snap.ambient_temp_c, snap.wind_speed_ms)[0] for p in range(len(base_r))],
            dtype=float,
        )
        ins = base_ins.copy()
        for lid in snap.outaged_lines:
            if lid in line_pos:
                ins[line_pos[lid]] = False
        net.line["r_ohm_per_km"] = r_adj
        net.line["in_service"] = ins

        if len(net.load) > 0:
            lp_s = base_lp.copy()
            lq_s = base_lq.copy()
            for z, m in load_masks.items():
                if abs(load_base_p[z]) > 1e-6 and z in snap.zone_load_p_mw:
                    lp_s[m] *= snap.zone_load_p_mw[z] / load_base_p[z]
                if abs(load_base_q[z]) > 1e-6 and z in snap.zone_load_q_mvar:
                    lq_s[m] *= snap.zone_load_q_mvar[z] / load_base_q[z]
            net.load["p_mw"] = lp_s
            net.load["q_mvar"] = lq_s

        if len(net.gen) > 0:
            gp_s = base_gp.copy()
            for g_i in range(len(gp_s)):
                if gen_slack[g_i]:
                    continue
                z = gen_zones[g_i]
                denom = gen_base_p.get(z, 0.0)
                if denom > 1e-6 and z in snap.zone_gen_p_mw:
                    gp_s[g_i] = min(max(gp_s[g_i] * (snap.zone_gen_p_mw[z] / denom), base_gmin[g_i]), base_gmax[g_i])
            net.gen["p_mw"] = gp_s

        try:
            pp.runpp(net, algorithm="nr", init="auto", numba=use_numba(), max_iteration=30, tolerance_mva=1e-6)
        except Exception:
            return False, 1e12
        if not bool(net.converged):
            return False, 1e12

        pf_arr = net.res_line["p_from_mw"].to_numpy()
        for lid, p_obs in snap.observed_line_p_from_mw.items():
            if lid in line_pos:
                val = float(pf_arr[line_pos[lid]])
                if math.isfinite(val):
                    d = (val - p_obs) / flow_scale
                    res_sq += d * d
        for bid, v_obs in snap.observed_bus_vm_pu.items():
            if bid in net.res_bus.index:
                val = float(net.res_bus.loc[bid, "vm_pu"])
                if math.isfinite(val):
                    d = (val - v_obs) / vm_scale
                    res_sq += d * d

        z_loss = {z: 0.0 for z in zones}
        pl_ln = net.res_line["pl_mw"].to_numpy()
        for p_i in range(len(pl_ln)):
            pl = float(pl_ln[p_i])
            if math.isfinite(pl):
                z_loss[line_zf[p_i]] += 0.5 * pl
                z_loss[line_zt[p_i]] += 0.5 * pl
        if len(net.res_trafo) > 0:
            pl_tr = net.res_trafo["pl_mw"].to_numpy()
            for t_i in range(len(pl_tr)):
                pl = float(pl_tr[t_i])
                if math.isfinite(pl):
                    z_loss[tr_zh[t_i]] += 0.5 * pl
                    z_loss[tr_zl[t_i]] += 0.5 * pl
        for z, l_obs in snap.zone_reported_loss_mw.items():
            d = 0.8 * (z_loss.get(z, 0.0) - l_obs) / loss_scale
            res_sq += d * d

    return True, float(0.5 * res_sq)


def complete_hidden_topology(
    observed_grid: GridModel,
    observations: ObservationBundle,
    model: HiddenLinkGNN,
    cal_steps: list[int] | None = None,
    zone_residual_stats: dict[str, float] | None = None,
    config: LinkCompletionConfig | None = None,
) -> LinkCompletionReport:
    """Rank candidate hidden corridors with HiddenLinkGNN and accept only observation-improving links."""
    cfg = config or LinkCompletionConfig()
    model.eval()
    work = observed_grid.clone()
    bus_map = work.bus_map()

    if cal_steps is not None:
        step_set = set(cal_steps)
        raw_snaps = [s for s in observations.snapshots if s.step_index in step_set]
    else:
        raw_snaps = list(observations.snapshots)
    cal_snaps = _select_diverse_snapshots(raw_snaps, 3)

    base_pf = run_ac_power_flow(work)
    graph = encode_grid_to_graph(work, observation=None)
    cset = extract_candidate_pairs(
        work,
        base_pf=base_pf if base_pf.converged else None,
        zone_residual_stats=zone_residual_stats,
        min_hops=cfg.min_hops,
        max_hops=cfg.max_hops,
        bus_id_to_idx=graph.bus_id_to_idx,
    )

    ok_init, init_cost = _eval_obs_mismatch(work, cal_snaps)
    if not ok_init or not cset.pairs:
        return LinkCompletionReport(
            n_candidates_scored=len(cset.pairs),
            top_predictions=[],
            accepted_lines=[],
            initial_obs_cost=init_cost if ok_init else 0.0,
            final_obs_cost=init_cost if ok_init else 0.0,
            completed_grid=work,
        )

    with torch.no_grad():
        logits, param_delta = model(
            graph.node_features,
            graph.edge_index,
            graph.edge_features,
            cset.u_idx,
            cset.v_idx,
            cset.pair_scalars,
        )
        probs = torch.sigmoid(logits).tolist()
        deltas = param_delta.tolist()

    preds: list[CandidateLinkPrediction] = []
    for (u, v), p, (lr, lx), hops in zip(cset.pairs, probs, deltas, cset.hops):
        r_ref, x_ref, _c_ref, _i_ref, len_ref = _reference_line_params(work, bus_map[u].vn_kv)
        preds.append(
            CandidateLinkPrediction(
                from_bus=u,
                to_bus=v,
                probability=float(p),
                predicted_r_ohm_per_km=float(max(r_ref * math.exp(lr), 1e-5)),
                predicted_x_ohm_per_km=float(max(x_ref * math.exp(lx), 1e-4)),
                predicted_length_km=float(len_ref),
                hops=hops,
            )
        )
    preds.sort(key=lambda item: item.probability, reverse=True)

    cur_cost = init_cost
    accepted: list[LineSpec] = []
    next_id = max((ln.line_id for ln in work.lines), default=-1) + 1

    for pred in preds[: cfg.top_k_candidates]:
        if len(accepted) >= cfg.max_accept:
            break
        if pred.probability < cfg.min_prob_threshold:
            continue
        _r_ref, _x_ref, c_ref, i_ref, _len_ref = _reference_line_params(work, bus_map[pred.from_bus].vn_kv)
        best_cost = cur_cost
        best_line: LineSpec | None = None
        for scale in (0.5, 1.0, 2.0):
            cand_ln = LineSpec(
                line_id=next_id,
                name=f"GNNLink_{pred.from_bus}_{pred.to_bus}",
                from_bus=pred.from_bus,
                to_bus=pred.to_bus,
                length_km=pred.predicted_length_km,
                r_ohm_per_km=max(pred.predicted_r_ohm_per_km * scale, 1e-5),
                x_ohm_per_km=max(pred.predicted_x_ohm_per_km * scale, 1e-4),
                c_nf_per_km=c_ref * 0.5,
                max_i_ka=i_ref,
                in_service=True,
                provenance=Provenance.SYNTHETIC,
                r_uncertainty_rel=0.45,
                x_uncertainty_rel=0.45,
            )
            trial = work.clone()
            trial.lines.append(cand_ln)
            ok_t, cost_t = _eval_obs_mismatch(trial, cal_snaps)
            if ok_t and cost_t < best_cost:
                best_cost = cost_t
                best_line = cand_ln
        if best_line is not None and best_cost < cur_cost * 0.995:
            pred.accepted = True
            pred.obs_cost_delta = float(best_cost - cur_cost)
            work.lines.append(best_line)
            accepted.append(best_line)
            cur_cost = best_cost
            next_id += 1

    return LinkCompletionReport(
        n_candidates_scored=len(preds),
        top_predictions=preds[: cfg.top_k_candidates],
        accepted_lines=accepted,
        initial_obs_cost=float(init_cost),
        final_obs_cost=float(cur_cost),
        completed_grid=work,
    )
