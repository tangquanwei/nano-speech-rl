"""由 AISHELL2 的 trans.txt + wav.scp 生成 multitask.jsonl。

输出每行：{"key": utt_id, "path": 音频绝对路径, "target": 转录文本}

用法：
    python scripts/build_multitask_manifest.py \
        --root data/AISHELL2/data \
        --output data/AISHELL2/multitask.jsonl
"""

from __future__ import annotations

import argparse
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/AISHELL2/data",
                   help="包含 trans.txt / wav.scp / wav/ 的目录")
    p.add_argument("--output", default="data/AISHELL2/multitask.jsonl")
    args = p.parse_args()

    trans = {}
    with open(os.path.join(args.root, "trans.txt"), encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                trans[parts[0].strip()] = parts[1].strip()

    n_written, n_missing_trans, n_missing_wav = 0, 0, 0
    with open(os.path.join(args.root, "wav.scp"), encoding="utf-8") as fin, \
            open(args.output, "w", encoding="utf-8") as fout:
        for line in fin:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                parts = line.rstrip("\n").split()
            if len(parts) < 2:
                continue
            key, rel = parts[0].strip(), parts[1].strip()
            target = trans.get(key)
            if target is None:
                n_missing_trans += 1
                continue
            path = os.path.abspath(os.path.join(args.root, rel))
            if not os.path.exists(path):
                n_missing_wav += 1
                continue
            fout.write(json.dumps(
                {"key": key, "path": path, "target": target},
                ensure_ascii=False,
            ) + "\n")
            n_written += 1

    print(f"written: {n_written}")
    print(f"skipped (no transcript): {n_missing_trans}")
    print(f"skipped (wav missing): {n_missing_wav}")
    print(f"output: {args.output}")


if __name__ == "__main__":
    main()
