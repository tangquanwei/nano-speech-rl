"""按说话人把 multitask.jsonl 切成 train / dev / test。

用法：
    python scripts/split_manifest.py \
        --manifest data/AISHELL2/multitask.jsonl \
        --out-dir data/AISHELL2 \
        --dev-ratio 0.02 --test-ratio 0.02 --seed 42
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/AISHELL2/multitask.jsonl")
    p.add_argument("--out-dir", default="data/AISHELL2")
    p.add_argument("--dev-ratio", type=float, default=0.02)
    p.add_argument("--test-ratio", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    # 按说话人分组（path 形如 .../wav/C0001/IC....wav）
    by_spk = defaultdict(list)
    with open(args.manifest, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            spk = rec["path"].split("/")[-2]
            by_spk[spk].append(line)

    speakers = sorted(by_spk)
    random.Random(args.seed).shuffle(speakers)

    n = len(speakers)
    n_test = max(1, round(n * args.test_ratio))
    n_dev = max(1, round(n * args.dev_ratio))
    test_spks = set(speakers[:n_test])
    dev_spks = set(speakers[n_test:n_test + n_dev])
    train_spks = set(speakers[n_test + n_dev:])

    splits = {"train": train_spks, "dev": dev_spks, "test": test_spks}
    for name, spks in splits.items():
        out = os.path.join(args.out_dir, f"{name}.jsonl")
        n_utt = 0
        with open(out, "w", encoding="utf-8") as f:
            for spk in sorted(spks):
                for line in by_spk[spk]:
                    f.write(line)
                    n_utt += 1
        print(f"{name:5s}: {len(spks):5d} speakers, {n_utt:7d} utts -> {out}")


if __name__ == "__main__":
    main()
