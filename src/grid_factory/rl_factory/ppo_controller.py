"""CPU PyTorch clipped PPO meta-controller orchestrating Phase 5 self-improvement operators."""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field


class ImprovementAction(IntEnum):
    PHYSICS_CALIBRATE = 0
    CMA_ES_REFINE = 1
    MAP_ELITES_EXPLORE = 2
    GNN_LINK_COMPLETE = 3
    ACTIVE_QUERY_BEST = 4
    ADAPT_SURROGATE = 5


STATE_DIM = 12
NUM_ACTIONS = len(ImprovementAction)


class PPOConfig(BaseModel):
    hidden_dim: int = Field(default=64, ge=16)
    lr: float = Field(default=3e-3, gt=0.0)
    gamma: float = Field(default=0.95, ge=0.0, le=1.0)
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0)
    clip_eps: float = Field(default=0.20, gt=0.0, lt=1.0)
    vf_coef: float = Field(default=0.5, ge=0.0)
    ent_coef: float = Field(default=0.02, ge=0.0)
    ppo_epochs: int = Field(default=4, ge=1)
    max_grad_norm: float = Field(default=0.5, gt=0.0)
    seed: int = 42


class PPOTransition(BaseModel):
    state: list[float]
    action: int
    action_mask: list[float]
    log_prob: float
    value: float
    reward: float
    done: bool


class PPOUpdateMetrics(BaseModel):
    n_transitions: int
    policy_loss: float
    value_loss: float
    entropy: float
    total_loss: float


def build_controller_state(
    obs_cost: float,
    cost_rel_gain: float,
    public_score: float,
    budget_frac: float,
    step_frac: float,
    frac_inferred_lines: float,
    frac_inferred_zones: float,
    mean_r_unc: float,
    max_zone_res: float,
    n_synth_lines: int,
    surrogate_ready: bool,
    stagnation_count: int,
) -> np.ndarray:
    """Build normalized 12-dim controller observation vector strictly from public signals."""
    vec = np.array(
        [
            float(np.tanh(max(obs_cost, 0.0) / 50.0)),
            float(np.clip(cost_rel_gain, -1.0, 1.0)),
            float(np.clip(public_score, 0.0, 1.0)),
            float(np.clip(budget_frac, 0.0, 1.0)),
            float(np.clip(step_frac, 0.0, 1.0)),
            float(np.clip(frac_inferred_lines, 0.0, 1.0)),
            float(np.clip(frac_inferred_zones, 0.0, 1.0)),
            float(np.clip(mean_r_unc, 0.0, 1.0)),
            float(min(max(max_zone_res, 0.0), 5.0) / 5.0),
            float(min(max(n_synth_lines, 0), 5) / 5.0),
            1.0 if surrogate_ready else 0.0,
            float(min(max(stagnation_count, 0), 4) / 4.0),
        ],
        dtype=np.float32,
    )
    return vec


class PPOPolicyNetwork(nn.Module):
    """Actor-critic MLP with masked categorical policy head."""

    def __init__(self, state_dim: int = STATE_DIM, num_actions: int = NUM_ACTIONS, hidden_dim: int = 64) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.hidden_dim = hidden_dim
        self.trunk = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden_dim, num_actions)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, state: torch.Tensor, action_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(state)
        logits = self.actor(z)
        if action_mask is not None:
            logits = logits.masked_fill(action_mask < 0.5, -1e9)
        value = self.critic(z).squeeze(-1)
        return logits, value


class PPOController:
    """Clipped PPO agent selecting improvement operators under dynamic action masks."""

    def __init__(self, config: PPOConfig | None = None) -> None:
        self.config = config or PPOConfig()
        torch.manual_seed(self.config.seed)
        self.rng = np.random.default_rng(self.config.seed)
        self.net = PPOPolicyNetwork(STATE_DIM, NUM_ACTIONS, self.config.hidden_dim)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.config.lr)
        self.buffer: list[PPOTransition] = []

    def select_action(
        self,
        state: np.ndarray,
        action_mask: np.ndarray,
        deterministic: bool = False,
    ) -> tuple[ImprovementAction, float, float, list[float]]:
        """Choose a valid action respecting `action_mask`."""
        mask_arr = np.asarray(action_mask, dtype=np.float32)
        if mask_arr.sum() <= 0.0:
            mask_arr = np.ones(NUM_ACTIONS, dtype=np.float32)

        st_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        mk_t = torch.tensor(mask_arr, dtype=torch.float32).unsqueeze(0)

        self.net.eval()
        with torch.no_grad():
            logits, value_t = self.net(st_t, mk_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0)
            # Zero out masked entries exactly against float rounding.
            probs = probs * torch.tensor(mask_arr, dtype=torch.float32)
            probs = probs / torch.clamp(probs.sum(), min=1e-12)
            dist = torch.distributions.Categorical(probs=probs)
            if deterministic:
                act_idx = int(torch.argmax(probs).item())
            else:
                act_idx = int(dist.sample().item())
            log_prob = float(dist.log_prob(torch.tensor(act_idx)).item())
            value = float(value_t.item())
        return ImprovementAction(act_idx), log_prob, value, [float(p) for p in probs.tolist()]

    def record_transition(
        self,
        state: np.ndarray,
        action: ImprovementAction | int,
        action_mask: np.ndarray,
        log_prob: float,
        value: float,
        reward: float,
        done: bool,
    ) -> None:
        self.buffer.append(
            PPOTransition(
                state=[float(x) for x in state],
                action=int(action),
                action_mask=[float(x) for x in action_mask],
                log_prob=float(log_prob),
                value=float(value),
                reward=float(reward),
                done=bool(done),
            )
        )

    def update(self) -> PPOUpdateMetrics:
        """Run clipped PPO epochs over buffered transitions using GAE and clear the buffer."""
        if not self.buffer:
            return PPOUpdateMetrics(n_transitions=0, policy_loss=0.0, value_loss=0.0, entropy=0.0, total_loss=0.0)

        n = len(self.buffer)
        states = torch.tensor([t.state for t in self.buffer], dtype=torch.float32)
        actions = torch.tensor([t.action for t in self.buffer], dtype=torch.long)
        masks = torch.tensor([t.action_mask for t in self.buffer], dtype=torch.float32)
        old_log_probs = torch.tensor([t.log_prob for t in self.buffer], dtype=torch.float32)
        rewards = np.array([t.reward for t in self.buffer], dtype=np.float32)
        values = np.array([t.value for t in self.buffer], dtype=np.float32)
        dones = np.array([1.0 if t.done else 0.0 for t in self.buffer], dtype=np.float32)

        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for i in reversed(range(n)):
            next_val = 0.0 if (i == n - 1 or dones[i] > 0.5) else values[i + 1]
            non_term = 1.0 - dones[i]
            delta = rewards[i] + self.config.gamma * next_val * non_term - values[i]
            last_gae = delta + self.config.gamma * self.config.gae_lambda * non_term * last_gae
            advantages[i] = last_gae
        returns = advantages + values

        adv_t = torch.tensor(advantages, dtype=torch.float32)
        if adv_t.numel() > 1 and float(adv_t.std().item()) > 1e-6:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)
        ret_t = torch.tensor(returns, dtype=torch.float32)

        self.net.train()
        last_pi_loss = 0.0
        last_v_loss = 0.0
        last_ent = 0.0
        last_tot = 0.0
        for _ in range(self.config.ppo_epochs):
            logits, v_pred = self.net(states, masks)
            dist = torch.distributions.Categorical(logits=logits)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            ratio = torch.exp(torch.clamp(new_log_probs - old_log_probs, -10.0, 10.0))
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps) * adv_t
            pi_loss = -torch.min(surr1, surr2).mean()
            v_loss = F.mse_loss(v_pred, ret_t)
            tot_loss = pi_loss + self.config.vf_coef * v_loss - self.config.ent_coef * entropy

            self.optimizer.zero_grad(set_to_none=True)
            tot_loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), self.config.max_grad_norm)
            self.optimizer.step()

            last_pi_loss = float(pi_loss.item())
            last_v_loss = float(v_loss.item())
            last_ent = float(entropy.item())
            last_tot = float(tot_loss.item())

        self.buffer.clear()
        self.net.eval()
        return PPOUpdateMetrics(
            n_transitions=n,
            policy_loss=last_pi_loss,
            value_loss=last_v_loss,
            entropy=last_ent,
            total_loss=last_tot,
        )


def pretrain_ppo_policy(
    controller: PPOController,
    n_episodes: int = 40,
    steps_per_episode: int = 6,
    seed: int = 42,
) -> dict[str, float]:
    """Pretrain PPO on a fast synthetic meta-MDP modeling operator payoffs and diminishing returns."""
    rng = np.random.default_rng(seed)
    ep_rewards: list[float] = []
    last_metrics: PPOUpdateMetrics | None = None

    for ep in range(n_episodes):
        obs_cost = float(rng.uniform(2.0, 45.0))
        init_cost = obs_cost
        public_score = float(np.clip(0.15 + 0.35 * np.exp(-obs_cost / 18.0), 0.05, 0.70))
        budget_frac = float(rng.uniform(0.0, 1.0))
        frac_inf_lines = float(rng.uniform(0.2, 1.0))
        frac_inf_zones = float(rng.uniform(0.3, 1.0))
        mean_r_unc = float(rng.uniform(0.12, 0.45))
        max_z_res = float(rng.uniform(0.5, 4.0))
        n_synth = 0
        surr_ready = False
        stag = 0
        cal_uses = 0
        ep_r = 0.0

        for step in range(steps_per_episode):
            state = build_controller_state(
                obs_cost=obs_cost,
                cost_rel_gain=(init_cost - obs_cost) / max(init_cost, 1e-6),
                public_score=public_score,
                budget_frac=budget_frac,
                step_frac=step / max(steps_per_episode, 1),
                frac_inferred_lines=frac_inf_lines,
                frac_inferred_zones=frac_inf_zones,
                mean_r_unc=mean_r_unc,
                max_zone_res=max_z_res,
                n_synth_lines=n_synth,
                surrogate_ready=surr_ready,
                stagnation_count=stag,
            )
            mask = np.ones(NUM_ACTIONS, dtype=np.float32)
            if budget_frac < 0.2:
                mask[int(ImprovementAction.ACTIVE_QUERY_BEST)] = 0.0
            act, lp, val, _probs = controller.select_action(state, mask, deterministic=False)

            d_score = 0.0
            cost_spend = 0.0
            if act == ImprovementAction.PHYSICS_CALIBRATE:
                gain = (0.14 if cal_uses == 0 else 0.03) * mean_r_unc / 0.25 + float(rng.normal(0.0, 0.01))
                d_score = max(0.0, gain)
                cal_uses += 1
                mean_r_unc *= 0.65
            elif act == ImprovementAction.CMA_ES_REFINE:
                d_score = max(0.0, (0.04 + 0.05 * (stag >= 1)) * (mean_r_unc / 0.20) + float(rng.normal(0.0, 0.01)))
                mean_r_unc *= 0.85
            elif act == ImprovementAction.MAP_ELITES_EXPLORE:
                d_score = max(0.0, (0.03 + 0.06 * (stag >= 2)) * frac_inf_lines + float(rng.normal(0.0, 0.012)))
                if d_score > 0.02:
                    n_synth = min(n_synth + 1, 5)
            elif act == ImprovementAction.GNN_LINK_COMPLETE:
                d_score = max(0.0, 0.06 * frac_inf_lines * (1.0 if n_synth < 2 else 0.2) + float(rng.normal(0.0, 0.01)))
                if d_score > 0.015:
                    n_synth = min(n_synth + 1, 5)
                    max_z_res *= 0.82
            elif act == ImprovementAction.ACTIVE_QUERY_BEST:
                cost_spend = 0.25
                budget_frac = max(0.0, budget_frac - cost_spend)
                d_score = max(0.0, 0.11 * frac_inf_zones + 0.03 * max_z_res / 3.0 + float(rng.normal(0.0, 0.01)))
                frac_inf_zones *= 0.55
            elif act == ImprovementAction.ADAPT_SURROGATE:
                d_score = max(0.0, (0.025 if not surr_ready else 0.01) + float(rng.normal(0.0, 0.008)))
                surr_ready = True

            promoted = d_score >= 0.012
            if promoted:
                public_score = min(0.98, public_score + d_score)
                obs_cost *= max(0.45, 1.0 - 2.0 * d_score)
                max_z_res *= max(0.55, 1.0 - 1.5 * d_score)
                stag = 0
            else:
                stag = min(stag + 1, 4)

            reward = 2.0 * d_score + (0.08 if promoted else 0.0) - 0.03 * cost_spend - 0.01
            done = step == steps_per_episode - 1
            controller.record_transition(state, act, mask, lp, val, reward, done)
            ep_r += reward

        ep_rewards.append(ep_r)
        if (ep + 1) % 8 == 0 or ep == n_episodes - 1:
            last_metrics = controller.update()

    return {
        "n_episodes": float(n_episodes),
        "mean_episode_reward": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
        "final_policy_loss": last_metrics.policy_loss if last_metrics else 0.0,
        "final_value_loss": last_metrics.value_loss if last_metrics else 0.0,
        "final_entropy": last_metrics.entropy if last_metrics else 0.0,
    }


def save_ppo_policy(controller: PPOController, path: str | Path) -> None:
    """Save PPO controller weights and config safely."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": controller.net.state_dict(),
            "config": controller.config.model_dump(),
        },
        p,
    )


def load_ppo_policy(path: str | Path) -> PPOController:
    """Load a PPO controller checkpoint safely using `weights_only=True`."""
    ckpt: dict[str, Any] = torch.load(Path(path), map_location="cpu", weights_only=True)
    cfg = PPOConfig.model_validate(ckpt["config"])
    ctrl = PPOController(config=cfg)
    ctrl.net.load_state_dict(ckpt["state_dict"])
    ctrl.net.eval()
    return ctrl
