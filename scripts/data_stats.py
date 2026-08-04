"""统计 multitask.jsonl：条数、音频时长分布、采样率、文本长度分布、说话人数。

用法：python scripts/data_stats.py [--manifest data/AISHELL2/multitask.jsonl] [--workers 16]
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool

import numpy as np
import soundfile as sf


def probe(line: str):
    rec = json.loads(line)
    try:
        info = sf.info(rec["path"])
        dur = info.frames / info.samplerate
        sr = info.samplerate
    except Exception:
        dur, sr = -1.0, -1
    spk = rec["path"].split("/")[-2]  # .../wav/C0001/IC....wav → C0001
    return dur, sr, len(rec["target"]), spk


def pct(arr, q):
    return float(np.percentile(arr, q))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="data/AISHELL2/multitask.jsonl")
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        lines = f.readlines()
    print(f"manifest entries: {len(lines)}")

    durs, srs, tlens, spks = [], [], [], []
    with Pool(args.workers) as pool:
        for i, r in enumerate(pool.imap(probe, lines, chunksize=512), 1):
            durs.append(r[0]); srs.append(r[1]); tlens.append(r[2]); spks.append(r[3])
            if i % 100000 == 0:
                print(f"  probed {i}...", flush=True)

    durs = np.array(durs)
    tlens = np.array(tlens)
    bad = int((durs < 0).sum())
    ok = durs[durs >= 0]

    print("\n===== 音频时长（秒） =====")
    print(f"total      : {ok.sum() / 3600:.1f} 小时")
    print(f"mean       : {ok.mean():.2f}")
    print(f"std        : {ok.std():.2f}")
    print(f"min        : {ok.min():.2f}")
    print(f"p25/p50/p75: {pct(ok, 25):.2f} / {pct(ok, 50):.2f} / {pct(ok, 75):.2f}")
    print(f"p95/p99    : {pct(ok, 95):.2f} / {pct(ok, 99):.2f}")
    print(f"max        : {ok.max():.2f}")
    print(f" unreadable: {bad}")

    print("\n===== 时长分桶 =====")
    bins = [0, 1, 2, 3, 5, 8, 12, 20, 60]
    hist, _ = np.histogram(ok, bins=bins)
    for lo, hi, c in zip(bins[:-1], bins[1:], hist):
        print(f"  [{lo:>2}s, {hi:>2}s): {c:>7}  ({c / len(ok) * 100:.1f}%)")

    print("\n===== 采样率 =====")
    for sr, c in Counter(srs).most_common():
        print(f"  {sr}: {c}")

    print("\n===== 文本长度（字符数） =====")
    print(f"mean       : {tlens.mean():.1f}")
    print(f"p25/p50/p75: {pct(tlens, 25):.0f} / {pct(tlens, 50):.0f} / {pct(tlens, 75):.0f}")
    print(f"p95/p99    : {pct(tlens, 95):.0f} / {pct(tlens, 99):.0f}")
    print(f"max        : {tlens.max()}")

    print("\n===== 说话人 =====")
    spk_counts = Counter(spks)
    print(f"speakers   : {len(spk_counts)}")
    utt_per_spk = np.array(list(spk_counts.values()))
    print(f"utt/speaker: mean {utt_per_spk.mean():.0f}, "
          f"min {utt_per_spk.min()}, max {utt_per_spk.max()}")


if __name__ == "__main__":
    main()
