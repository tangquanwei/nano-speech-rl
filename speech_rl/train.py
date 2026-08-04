"""训练入口。

用法：
    # 合成数据冒烟测试（验证训练循环本身，不需要真实数据）
    python -m speech_rl.train --smoke --max-steps 2

    # 真实训练
    python -m speech_rl.train \
        --model models/Qwen3-ASR-0.6B \
        --data data/train.jsonl \
        --batch-size 2 --group-size 4 \
        --rl-loss reinforce --sft-coef 0.1 --kl-coef 0.01 \
        --lr 1e-6 --epochs 1
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import soundfile as sf

from speech_rl import npu_compat as device_utils
from speech_rl.dataset import build_dataloader
from speech_rl.policy import SpeechPolicy
from speech_rl.trainer import TrainConfig, Trainer


def make_smoke_manifest(path: str, n: int = 8, seed: int = 0) -> str:
    """生成合成音频 + 随机文本的 manifest，仅用于验证训练循环。"""
    rng = np.random.default_rng(seed)
    os.makedirs(path, exist_ok=True)
    manifest = os.path.join(path, "manifest.jsonl")
    refs = ["今天天气很好", "hello world", "请打开空调", "this is a test"]
    with open(manifest, "w", encoding="utf-8") as f:
        for i in range(n):
            sr = 16000
            dur = rng.uniform(0.5, 1.5)
            freq = rng.uniform(200, 800)
            t = np.arange(int(sr * dur)) / sr
            wav = (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
            wav_path = os.path.join(path, f"smoke_{i}.wav")
            sf.write(wav_path, wav, sr)
            f.write(json.dumps({"audio": wav_path, "text": refs[i % len(refs)]},
                               ensure_ascii=False) + "\n")
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen3-ASR-0.6B")
    p.add_argument("--data", default=None, help="训练 manifest（JSONL）")
    p.add_argument("--smoke", action="store_true", help="用合成数据跑冒烟测试")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=0, help="0 = 不限制")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--rl-loss", choices=["reinforce", "ppo"], default="reinforce")
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=1)
    p.add_argument("--sft-coef", type=float, default=0.1)
    p.add_argument("--kl-coef", type=float, default=0.01)
    p.add_argument("--hotword-coef", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--log-dir", default="runs/default")
    p.add_argument("--save-dir", default=None)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--full-finetune", action="store_true",
                   help="不冻结 audio encoder（默认冻结）")
    args = p.parse_args()

    device_utils.manual_seed_all(args.seed)

    if args.smoke:
        args.data = make_smoke_manifest("data/smoke")
    if not args.data:
        p.error("--data 或 --smoke 必须提供一个")

    policy = SpeechPolicy(
        args.model,
        freeze_audio_encoder=not args.full_finetune,
    )
    # reference policy 是 RL 开始前的冻结副本（TODO.md 第十五节）
    ref_policy = None
    if args.kl_coef > 0:
        ref_policy = SpeechPolicy(args.model, freeze_audio_encoder=True)
        ref_policy.model.eval()
        for prm in ref_policy.model.parameters():
            prm.requires_grad_(False)

    cfg = TrainConfig(
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        rl_loss_type=args.rl_loss,
        clip_eps=args.clip_eps,
        ppo_epochs=args.ppo_epochs,
        sft_coef=args.sft_coef,
        kl_coef=args.kl_coef,
        hotword_coef=args.hotword_coef,
        lr=args.lr,
        log_dir=args.log_dir,
        save_dir=args.save_dir,
        save_every=args.save_every,
    )
    trainer = Trainer(policy, ref_policy, cfg)

    dataloader = build_dataloader(args.data, batch_size=args.batch_size)
    trainer.train(dataloader, epochs=args.epochs, log_every=args.log_every,
                  max_steps=args.max_steps)
    trainer.close()


if __name__ == "__main__":
    main()
