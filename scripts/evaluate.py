"""在 manifest（JSONL）上跑 greedy 解码评估，报告混合 CER/WER。

用法：
    python scripts/evaluate.py \
        --model models/Qwen3-ASR-0.6B \
        --data data/AISHELL2/test.jsonl \
        --batch-size 32 --output runs/eval_test.jsonl
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from qwen_asr.inference.utils import parse_asr_output

from speech_rl.dataset import load_audio
from speech_rl.policy import SpeechPolicy
from speech_rl.reward import error_rate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/Qwen3-ASR-0.6B")
    p.add_argument("--data", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--limit", type=int, default=0, help="0 = 全部")
    p.add_argument("--sample", type=int, default=0, help="随机采样 N 条（0 = 不采样）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", default=None, help="保存预测 jsonl")
    args = p.parse_args()

    records = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    if args.sample > 0:
        import random
        random.Random(args.seed).shuffle(records)
        records = records[: args.sample]
    if args.limit > 0:
        records = records[: args.limit]
    print(f"eval samples: {len(records)}")

    policy = SpeechPolicy(args.model)
    policy.model.eval()
    processor = policy.processor

    fout = open(args.output, "w", encoding="utf-8") if args.output else None
    ers = []
    for start in range(0, len(records), args.batch_size):
        chunk = records[start : start + args.batch_size]
        audios = [load_audio(r.get("audio") or r.get("path")) for r in chunk]
        prompts = [policy.build_prompt() for _ in chunk]

        inputs = processor(text=prompts, audio=audios, return_tensors="pt", padding=True)
        inputs = inputs.to(policy.device).to(policy.dtype)
        with torch.no_grad():
            out = policy.model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False
            )
        gen = out.sequences[:, inputs["input_ids"].shape[1]:]
        raws = processor.tokenizer.batch_decode(gen, skip_special_tokens=True)

        for rec, raw in zip(chunk, raws):
            _, text = parse_asr_output(raw)
            ref = rec.get("text") or rec.get("target")
            er = error_rate(ref, text)
            ers.append(er)
            if fout:
                fout.write(json.dumps(
                    {"key": rec.get("key"),
                     "path": rec.get("path") or rec.get("audio"),
                     "reference": ref, "hypothesis": text,
                     "raw": raw, "error_rate": er},
                    ensure_ascii=False) + "\n")

        done = min(start + args.batch_size, len(records))
        if done % (args.batch_size * 10) < args.batch_size or done == len(records):
            print(f"  {done}/{len(records)}  running CER={np.mean(ers):.4f}", flush=True)

    ers = np.array(ers)
    print("\n===== 评估结果 =====")
    print(f"samples     : {len(ers)}")
    print(f"mean ER     : {ers.mean():.4f}")
    print(f"median ER   : {np.median(ers):.4f}")
    print(f"exact match : {(ers == 0).mean() * 100:.1f}%")
    print(f"ER > 0.5    : {(ers > 0.5).mean() * 100:.1f}%")
    if fout:
        fout.close()
        print(f"predictions : {args.output}")


if __name__ == "__main__":
    main()
