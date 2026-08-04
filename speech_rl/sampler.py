"""Sampler：对 batch 中每条语音做 group rollout。

必须用 sampling（TODO.md 第六节）：policy gradient 需要 ŷ ~ π_θ，
greedy decoding 会让同一条语音永远产生同一答案、探索消失。
"""

from __future__ import annotations

from typing import Dict, List

import torch

from qwen_asr.inference.utils import parse_asr_output

from speech_rl.policy import SpeechPolicy
from speech_rl.trajectory import Trajectory


@torch.no_grad()
def rollout_group(
    policy: SpeechPolicy,
    batch: List[Dict],
    group_size: int = 4,
    **gen_kwargs,
) -> List[Trajectory]:
    """batch: dataset collate 后的样本列表，每个元素含
    audio (np.ndarray) / text (str) / language / hotwords。
    """
    trajectories: List[Trajectory] = []
    for gid, item in enumerate(batch):
        samples = policy.generate_group(
            item["audio"],
            context=item.get("context", ""),
            group_size=group_size,
            **gen_kwargs,
        )
        for s in samples:
            _, text = parse_asr_output(s.raw_text)
            trajectories.append(
                Trajectory(
                    prompt_ids=s.prompt_ids,
                    response_ids=s.response_ids,
                    input_features=s.input_features,
                    feature_mask=s.feature_mask,
                    reference_text=item["text"],
                    response_text=text,
                    group_id=gid,
                    meta={"hotwords": item.get("hotwords"), "raw_text": s.raw_text},
                )
            )
    return trajectories
