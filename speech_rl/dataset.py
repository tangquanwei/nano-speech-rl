"""Dataset：JSONL manifest 驱动的 ASR 数据集。

支持两种 manifest 格式（每行一个 JSON）：

1. 原生格式：
    {"audio": "path/to.wav", "text": "参考转录", "language": "Chinese",   # 可选
     "hotwords": ["热词1", "热词2"], "context": "上下文提示文本"}            # 均可选
2. multitask 格式（AISHELL2 等，scripts/build_multitask_manifest.py 生成）：
    {"key": "utt_id", "path": "path/to.wav", "target": "参考转录"}

音频统一转为 16kHz 单声道 float32。
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset

SAMPLE_RATE = 16000


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    wav, orig_sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)  # 转单声道
    if orig_sr != sr:
        # 简单线性插值重采样（最小依赖；高质量需求可换 librosa/soxr）
        n_out = int(round(len(wav) * sr / orig_sr))
        wav = np.interp(
            np.linspace(0, len(wav) - 1, n_out),
            np.arange(len(wav)),
            wav,
        ).astype(np.float32)
    return wav


class ASRDataset(Dataset):
    def __init__(self, manifest_path: str):
        self.records: List[Dict] = []
        with open(manifest_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.records.append(json.loads(line))
        if not self.records:
            raise ValueError(f"empty manifest: {manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        # 兼容两种 manifest 字段：{"audio","text"} 或 multitask 风格 {"key","path","target"}
        audio_path = rec.get("audio") or rec.get("path")
        text = rec.get("text") or rec.get("target")
        return {
            "audio": load_audio(audio_path),
            "text": text,
            "language": rec.get("language"),
            "hotwords": rec.get("hotwords"),
            "context": rec.get("context", ""),
        }


def collate_fn(items: List[Dict]) -> List[Dict]:
    """不 padding，保持变长音频列表，由 rollout / score 各自处理。"""
    return items


def build_dataloader(
    manifest_path: str, batch_size: int, shuffle: bool = True, num_workers: int = 0
) -> DataLoader:
    ds = ASRDataset(manifest_path)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )
