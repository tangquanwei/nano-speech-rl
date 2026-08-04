"""Trajectory：一次 rollout 的样本结构 + group advantage + batch 整理。

token 对齐约定（TODO.md 第九节，全框架最重要的不变量）：

    full_ids = prompt_ids + response_ids          # 长度 L
    tok_lp[i, p] = log pi(token at position p+1 | 前 p+1 个 token)
                                                 # p ∈ [0, L-2]，最后一列恒为 0
    response 第 j 个 token 在 full_ids 中的位置是 prompt_len + j，
    它由 logits 位置 prompt_len - 1 + j 预测，
    因此 response_mask[i, prompt_len - 1 + j] = 1。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch


@dataclass
class Trajectory:
    prompt_ids: List[int]
    response_ids: List[int]          # 模型自己生成的 token（含结尾 <|im_end|>）
    input_features: torch.Tensor     # [n_mels, T_frames]，未 padding
    feature_mask: torch.Tensor       # [T_frames]

    reference_text: str
    response_text: str

    group_id: int = -1               # 同一条语音的 G 个采样共享一个 group_id
    reward: float = 0.0
    advantage: float = 0.0
    old_logprobs: Optional[torch.Tensor] = None

    meta: Dict = field(default_factory=dict)


def compute_group_advantages(trajectories: List[Trajectory], eps: float = 1e-6) -> None:
    """GRPO 风格组内标准化 advantage：A = (R - mu_i) / (sigma_i + eps)。

    sigma_i = 0（全对或全错的组）时 advantage 全为 0，该组不贡献梯度。
    """
    groups: Dict[int, List[Trajectory]] = defaultdict(list)
    for t in trajectories:
        groups[t.group_id].append(t)
    for group in groups.values():
        rewards = torch.tensor([t.reward for t in group], dtype=torch.float32)
        mu = rewards.mean()
        sigma = rewards.std(correction=0)
        for t, r in zip(group, rewards):
            t.advantage = ((r - mu) / (sigma + eps)).item()


@dataclass
class RlBatch:
    input_ids: torch.Tensor          # [N, L_max] 右 padding
    attention_mask: torch.Tensor     # [N, L_max]
    response_mask: torch.Tensor      # [N, L_max]，标记 logits 位置（见模块 docstring）
    input_features: torch.Tensor     # [N, n_mels, T_max]
    feature_mask: torch.Tensor       # [N, T_max]
    advantages: torch.Tensor         # [N]
    rewards: torch.Tensor            # [N]


def collate_trajectories(trajectories: List[Trajectory], pad_id: int) -> RlBatch:
    device = trajectories[0].input_features.device
    n = len(trajectories)
    seqs = [t.prompt_ids + t.response_ids for t in trajectories]
    prompt_lens = [len(t.prompt_ids) for t in trajectories]
    l_max = max(len(s) for s in seqs)

    input_ids = torch.full((n, l_max), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((n, l_max), dtype=torch.long)
    response_mask = torch.zeros((n, l_max), dtype=torch.float32)
    for i, (s, pl, t) in enumerate(zip(seqs, prompt_lens, trajectories)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, : len(s)] = 1
        for j in range(len(t.response_ids)):
            response_mask[i, pl - 1 + j] = 1.0

    n_mels = trajectories[0].input_features.shape[0]
    t_max = max(t.input_features.shape[1] for t in trajectories)
    input_features = torch.zeros((n, n_mels, t_max))
    feature_mask = torch.zeros((n, t_max), dtype=torch.long)
    for i, t in enumerate(trajectories):
        t_len = t.input_features.shape[1]
        input_features[i, :, :t_len] = t.input_features.float().cpu()
        feature_mask[i, :t_len] = 1

    return RlBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        response_mask=response_mask,
        input_features=input_features,
        feature_mask=feature_mask,
        advantages=torch.tensor([t.advantage for t in trajectories], dtype=torch.float32),
        rewards=torch.tensor([t.reward for t in trajectories], dtype=torch.float32),
    )
