"""从评估预测文件过滤难例，生成训练用 manifest（multitask 格式 + 诊断字段）。

用法：
    python scripts/filter_hard_samples.py \
        --predictions runs/eval_train60k.jsonl \
        --output data/AISHELL2/train_hard.jsonl \
        --min-er 0.0001 --max-er 1.0

默认保留所有 greedy 未完全正确的样本（ER > 0）。
--max-er 可排除"彻底听不懂"的样本（RL 探索区间之外的噪声）。
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--predictions", required=True)
    p.add_argument("--source", default="data/AISHELL2/train.jsonl",
                   help="原始 manifest，用 key 回查音频路径")
    p.add_argument("--output", required=True)
    p.add_argument("--min-er", type=float, default=0.0001)
    p.add_argument("--max-er", type=float, default=1.0)
    args = p.parse_args()

    key2path = {}
    with open(args.source, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            key2path[rec["key"]] = rec.get("path") or rec.get("audio")

    kept, missing_path = 0, 0
    ers = []
    with open(args.predictions, encoding="utf-8") as fin, \
            open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            rec = json.loads(line)
            er = rec["error_rate"]
            if not (args.min_er <= er <= args.max_er):
                continue
            path = key2path.get(rec["key"])
            if path is None:
                missing_path += 1
                continue
            fout.write(json.dumps({
                "key": rec["key"],
                "path": path,
                "target": rec["reference"],
                "error_rate": round(er, 4),
                "hypothesis": rec["hypothesis"],
            }, ensure_ascii=False) + "\n")
            kept += 1
            ers.append(er)

    total = sum(1 for _ in open(args.predictions, encoding="utf-8"))
    print(f"total: {total}, kept: {kept} ({kept / max(total, 1) * 100:.1f}%)")
    if missing_path:
        print(f"skipped (key not in source): {missing_path}")
    if ers:
        ers = np.array(ers)
        print(f"kept ER: mean {ers.mean():.3f}, p50 {np.median(ers):.3f}, "
              f"p95 {np.percentile(ers, 95):.3f}")
    print(f"output: {args.output}")


if __name__ == "__main__":
    main()
