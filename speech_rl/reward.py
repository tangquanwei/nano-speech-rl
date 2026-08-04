"""Reward：混合 CER/WER（中文按字、英文按词）+ 文本归一化 + hotword F1。

归一化规范（TODO.md 第七节）：
- CJK 字符（含日文假名、韩文音节）逐字作为单位 → CER；
- 连续拉丁字母/数字run作为一个词 → WER；
- 忽略大小写、删除标点；
- 中英混合时两种单位混排在同一序列里计算编辑距离。
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Sequence

_CJK_RANGES = (
    (0x4E00, 0x9FFF),    # CJK 统一汉字
    (0x3400, 0x4DBF),    # 扩展 A
    (0x3040, 0x30FF),    # 平假名 + 片假名
    (0xAC00, 0xD7AF),    # 韩文音节
    (0xF900, 0xFAFF),    # 兼容汉字
)


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in _CJK_RANGES)


def normalize_text(text: str) -> str:
    """小写化、去标点、压缩空白。"""
    text = text.lower()
    chars = []
    for ch in text:
        cat = unicodedata.category(ch)
        if cat.startswith("P") or cat.startswith("S"):
            chars.append(" ")
        else:
            chars.append(ch)
    return re.sub(r"\s+", " ", "".join(chars)).strip()


def tokenize_mixed(text: str) -> List[str]:
    """CJK 逐字，拉丁/数字连续段为词，返回单位序列。"""
    text = normalize_text(text)
    units: List[str] = []
    buf: List[str] = []

    def flush():
        if buf:
            units.append("".join(buf))
            buf.clear()

    for ch in text:
        if _is_cjk(ch):
            flush()
            units.append(ch)
        elif ch == " ":
            flush()
        else:
            buf.append(ch)
    flush()
    return units


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """标准 Levenshtein，O(len(ref)) 空间。"""
    if len(ref) < len(hyp):
        return edit_distance(hyp, ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def error_rate(reference: str, hypothesis: str) -> float:
    """混合 CER/WER：编辑距离 / 参考单位数。参考为空时退化为 0/1。"""
    ref_units = tokenize_mixed(reference)
    hyp_units = tokenize_mixed(hypothesis)
    if not ref_units:
        return 0.0 if not hyp_units else 1.0
    return edit_distance(ref_units, hyp_units) / len(ref_units)


def asr_reward(reference: str, hypothesis: str) -> float:
    """R = 1 - min(ER, 1)：完全正确 1，ER>=1 为 0。"""
    return 1.0 - min(error_rate(reference, hypothesis), 1.0)


def hotword_f1(reference: str, hypothesis: str, hotwords: Optional[List[str]]) -> Optional[float]:
    """hotword 集合级 F1。hotwords 为空返回 None（不参与 reward）。"""
    if not hotwords:
        return None
    ref_norm = normalize_text(reference)
    hyp_norm = normalize_text(hypothesis)
    words = [normalize_text(w) for w in hotwords]
    words = [w for w in words if w]
    if not words:
        return None
    n_ref = sum(1 for w in words if w in ref_norm)
    n_hyp = sum(1 for w in words if w in hyp_norm)
    hits = sum(1 for w in words if w in ref_norm and w in hyp_norm)
    if n_ref == 0:
        return None
    precision = hits / n_hyp if n_hyp else 0.0
    recall = hits / n_ref
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_reward(
    reference: str,
    hypothesis: str,
    hotwords: Optional[List[str]] = None,
    hotword_coef: float = 0.0,
) -> float:
    """R = (1 - min(ER,1)) + hotword_coef * F1_hotword。"""
    r = asr_reward(reference, hypothesis)
    f1 = hotword_f1(reference, hypothesis, hotwords)
    if f1 is not None and hotword_coef > 0:
        r += hotword_coef * f1
    return r
