"""Trainer：单卡同步 RL 训练循环（TODO.md 第十七节）。

每步：
    rollout → reward → group advantage → collate
    → 当前策略 logprob（带梯度）→ reference logprob（no_grad）
    → RL loss（REINFORCE 或 PPO）+ beta*KL + sft_coef*SFT
    → backward → clip grad → step
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from speech_rl import npu_compat as device_utils
from speech_rl.policy import PAD_ID, SpeechPolicy
from speech_rl.reward import compute_reward, error_rate
from speech_rl.sampler import rollout_group
from speech_rl.trajectory import RlBatch, collate_trajectories, compute_group_advantages


@dataclass
class TrainConfig:
    group_size: int = 4
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95

    rl_loss_type: str = "reinforce"    # "reinforce" | "ppo"
    clip_eps: float = 0.2
    ppo_epochs: int = 1

    sft_coef: float = 0.1
    kl_coef: float = 0.01
    hotword_coef: float = 0.0

    lr: float = 1e-6
    max_grad_norm: float = 1.0

    log_dir: str = "runs"
    save_dir: Optional[str] = None
    save_every: int = 0               # 0 = 不自动保存


# ---------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------

def reinforce_loss(tok_lp, response_mask, advantages):
    """L = -A * sum_t log pi(y_t)。tok_lp/response_mask: [N, L]，advantages: [N]。"""
    seq_logprob = (tok_lp * response_mask).sum(dim=-1)
    return -(advantages * seq_logprob).mean()


def ppo_loss(tok_lp, old_logprobs, response_mask, advantages, clip_eps):
    """PPO clipped surrogate（TODO.md 第十六节），token 级 ratio。"""
    ratio = torch.exp(tok_lp - old_logprobs)
    adv = advantages[:, None]
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    loss = -torch.minimum(unclipped, clipped)
    denom = response_mask.sum().clamp(min=1.0)
    clip_frac = ((ratio - 1.0).abs() > clip_eps).float()
    clip_frac = (clip_frac * response_mask).sum() / denom
    return (loss * response_mask).sum() / denom, clip_frac


def sampled_kl_loss(tok_lp, ref_logprobs, response_mask):
    """采样 token 上的 KL 近似（TODO.md 第十五节）。"""
    kl = (tok_lp - ref_logprobs) * response_mask
    return kl.sum() / response_mask.sum().clamp(min=1.0)


# ---------------------------------------------------------------------------
# trainer
# ---------------------------------------------------------------------------

class Trainer:
    def __init__(
        self,
        policy: SpeechPolicy,
        reference_policy: Optional[SpeechPolicy],
        config: TrainConfig,
    ):
        self.policy = policy
        self.ref = reference_policy
        self.cfg = config
        self.device = policy.device
        self.optimizer = torch.optim.AdamW(policy.trainable_parameters(), lr=config.lr)
        os.makedirs(config.log_dir, exist_ok=True)
        self._log_file = open(os.path.join(config.log_dir, "metrics.jsonl"), "a")
        self._step = 0

    # ------------------------------------------------------------------
    def train_step(self, batch: List[Dict]) -> Dict[str, float]:
        cfg = self.cfg

        # 1. rollout（no_grad，policy 内部 eval 模式）
        trajectories = rollout_group(
            self.policy,
            batch,
            group_size=cfg.group_size,
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
        )

        # 2. reward
        for t in trajectories:
            t.reward = compute_reward(
                t.reference_text, t.response_text,
                hotwords=t.meta.get("hotwords"), hotword_coef=cfg.hotword_coef,
            )

        # 3. group advantage
        compute_group_advantages(trajectories)

        # 4. collate
        rl_batch = collate_trajectories(trajectories, pad_id=PAD_ID)
        rl_batch.advantages = rl_batch.advantages.to(self.device)
        response_mask = rl_batch.response_mask.to(self.device)

        # 5. old logprobs（PPO 用；REINFORCE 下不用，跳过省一次前向）
        old_logprobs = None
        if cfg.rl_loss_type == "ppo":
            with torch.no_grad():
                old_logprobs, _ = self.policy.score(rl_batch)
            old_logprobs = old_logprobs.detach()

        # 6. reference logprobs（KL 用）
        ref_logprobs = None
        if self.ref is not None and cfg.kl_coef > 0:
            with torch.no_grad():
                ref_logprobs, _ = self.ref.score(rl_batch)
            ref_logprobs = ref_logprobs.detach()

        # 7-9. losses（PPO 可多 epoch；REINFORCE 恒为 1 epoch）
        metrics: Dict[str, float] = {}
        epochs = cfg.ppo_epochs if cfg.rl_loss_type == "ppo" else 1
        for _ in range(epochs):
            tok_lp, entropy = self.policy.score(rl_batch, return_entropy=True)

            if cfg.rl_loss_type == "ppo":
                rl_loss, clip_frac = ppo_loss(
                    tok_lp, old_logprobs, response_mask, rl_batch.advantages, cfg.clip_eps
                )
                metrics["train/clip_fraction"] = clip_frac.item()
            else:
                rl_loss = reinforce_loss(tok_lp, response_mask, rl_batch.advantages)

            kl = (
                sampled_kl_loss(tok_lp, ref_logprobs, response_mask)
                if ref_logprobs is not None
                else torch.zeros((), device=self.device)
            )
            sft = (
                self.policy.sft_loss(
                    [item["audio"] for item in batch],
                    [item["text"] for item in batch],
                    [item.get("language") for item in batch],
                )
                if cfg.sft_coef > 0
                else torch.zeros((), device=self.device)
            )

            loss = rl_loss + cfg.kl_coef * kl + cfg.sft_coef * sft

            self.optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.policy.trainable_parameters(), cfg.max_grad_norm
            )
            self.optimizer.step()

            metrics.update(
                {
                    "train/rl_loss": rl_loss.item(),
                    "train/kl": kl.item(),
                    "train/sft_loss": sft.item() if cfg.sft_coef > 0 else 0.0,
                    "train/entropy": (
                        (entropy * response_mask).sum()
                        / response_mask.sum().clamp(min=1.0)
                    ).item(),
                    "train/grad_norm": float(grad_norm),
                }
            )

        # 10. 统计指标（TODO.md 第十八节）
        rewards = rl_batch.rewards
        metrics.update(
            {
                "train/reward_mean": rewards.mean().item(),
                "train/reward_std": rewards.std(correction=0).item(),
                "train/error_rate": sum(
                    error_rate(t.reference_text, t.response_text) for t in trajectories
                )
                / len(trajectories),
                "train/response_length": sum(len(t.response_ids) for t in trajectories)
                / len(trajectories),
                "train/loss_total": loss.item(),
            }
        )
        return metrics

    # ------------------------------------------------------------------
    def train(self, dataloader, epochs: int = 1, log_every: int = 1, max_steps: int = 0):
        for epoch in range(epochs):
            for batch in dataloader:
                t0 = time.time()
                metrics = self.train_step(batch)
                metrics["train/epoch"] = epoch
                metrics["train/step"] = self._step
                metrics["train/step_time_s"] = round(time.time() - t0, 2)
                self._step += 1

                self._log_file.write(json.dumps(metrics, ensure_ascii=False) + "\n")
                self._log_file.flush()
                if self._step % log_every == 0:
                    printable = {k: (round(v, 4) if isinstance(v, float) else v)
                                 for k, v in metrics.items()}
                    print(f"[step {self._step}] {printable}")

                if (
                    self.cfg.save_dir
                    and self.cfg.save_every > 0
                    and self._step % self.cfg.save_every == 0
                ):
                    path = os.path.join(self.cfg.save_dir, f"step{self._step}")
                    os.makedirs(path, exist_ok=True)
                    self.policy.save(path)

                if max_steps > 0 and self._step >= max_steps:
                    return

    def close(self):
        self._log_file.close()
