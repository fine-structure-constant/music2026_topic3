# -*- coding: utf-8 -*-
"""C 特征与统计 · 生成质量核查。

对齐 ``docs/research-plan.md`` §4「生成质量」：

- 完整采样且解码后**至少两次起音**的片段比例（有效片段率）；
- 孤立延音（``HOLD``）次数与片段率；
- 重复率：批内**完全重复**（token 序列相同）与**移调等价重复**
  （每段起音音高减去首个起音音高后，保留休止、延音与精确网格位置）；
- 与训练集的完全重复与移调等价重复。

孤立 ``HOLD`` 按 ``docs/interfaces.md`` 在特征提取与解码时解释为静音，
但**先如实统计原始输出中的次数**，不改动原始序列。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

from .features import (
    MASK,
    clean_orphan_holds_to_rest,
    count_orphan_holds,
    exact_key,
    extract_onsets,
    is_complete,
    is_valid_segment,
    transposition_key,
)


def _decodable(tokens: Sequence[int]) -> bool:
    """按「孤立 HOLD → REST」规则后能否被 A 的 ``codec.from_grid`` 正常解码。"""
    from src.data.codec import from_grid

    if MASK in tokens:
        return False
    try:
        from_grid(clean_orphan_holds_to_rest(tokens), allow_truncated_tail=True)
        return True
    except ValueError:
        return False


def _ratio(num: int, den: int) -> float | None:
    return (num / den) if den else None


def _dup_stats(keys: Iterable[tuple]) -> dict[str, Any]:
    """批内重复：不同键数 / 总数，以及重复键覆盖的记录数。"""
    keys = list(keys)
    n = len(keys)
    if n == 0:
        return {"n": 0, "n_distinct": 0, "n_duplicate_records": 0, "duplicate_rate": None}
    counts: dict[tuple, int] = {}
    for k in keys:
        counts[k] = counts.get(k, 0) + 1
    dup_records = sum(c - 1 for c in counts.values() if c > 1)
    return {
        "n": n,
        "n_distinct": len(counts),
        "n_duplicate_records": dup_records,
        "duplicate_rate": _ratio(dup_records, n),
    }


def generated_quality_report(
    generated: Sequence[dict[str, Any]],
    train_tokens: Sequence[Sequence[int]],
) -> dict[str, Any]:
    """生成样本的质量总表（一个 dict，便于直接落 JSON 进报告）。"""
    toks = [list(r["tokens"]) for r in generated]
    n = len(toks)

    complete = sum(1 for t in toks if is_complete(t))
    decodable = sum(1 for t in toks if _decodable(t))
    valid = sum(1 for t in toks if is_valid_segment(t))

    onset_counts = [len(extract_onsets(t)) for t in toks]
    orphan_counts = [count_orphan_holds(t) for t in toks]
    orphan_segments = sum(1 for c in orphan_counts if c > 0)

    # 批内重复
    within_exact = _dup_stats(exact_key(t) for t in toks)
    within_transposed = _dup_stats(transposition_key(t) for t in toks)

    # 对训练集重复
    train_exact = {exact_key(t) for t in train_tokens}
    train_transposed = {transposition_key(t) for t in train_tokens}
    gen_exact_keys = [exact_key(t) for t in toks]
    gen_transp_keys = [transposition_key(t) for t in toks]
    exact_hits = sum(1 for k in gen_exact_keys if k in train_exact)
    transposed_hits = sum(1 for k in gen_transp_keys if k in train_transposed)

    return {
        "n_generated": n,
        "complete_sampling_rate": _ratio(complete, n),
        "codec_decodable_rate": _ratio(decodable, n),
        "valid_segment_rate": _ratio(valid, n),
        "n_complete": complete,
        "n_decodable": decodable,
        "n_valid": valid,
        "onset_count": {
            "mean": float(np.mean(onset_counts)) if n else None,
            "median": float(np.median(onset_counts)) if n else None,
            "min": int(min(onset_counts)) if n else None,
            "max": int(max(onset_counts)) if n else None,
            "n_with_fewer_than_two": int(sum(1 for c in onset_counts if c < 2)),
        },
        "orphan_hold": {
            "total": int(sum(orphan_counts)),
            "segments_with_orphan": int(orphan_segments),
            "segment_rate": _ratio(orphan_segments, n),
            "mean_per_segment": (float(np.mean(orphan_counts)) if n else None),
        },
        "duplicates_within_batch": {
            "exact": within_exact,
            "transposition_equivalent": within_transposed,
        },
        "duplicates_vs_train": {
            "train_size": len(train_tokens),
            "exact_hits": exact_hits,
            "exact_rate": _ratio(exact_hits, n),
            "transposition_hits": transposed_hits,
            "transposition_rate": _ratio(transposed_hits, n),
        },
    }


def reconstruction_quality_report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """重建/基线输出的完整性核查：是否残留 ``MASK``、是否可解码、孤立 ``HOLD`` 情况。

    注意 ``noised``：带噪输入**本来就不完整**（含 ``MASK``），因此
    ``decodable_rate`` 必然为 0，其 ``orphan_hold_*`` 也只是掩码把发声状态置为
    「不发声」后的统计假象（``MASK`` 之后的 ``HOLD`` 被计为孤立），
    **不代表生成缺陷**。这些字段只对完整输出（``reconstructed``/``baseline``/
    ``generated``）有解释意义，故该组标注 ``metrics_applicable: false``。
    """
    out: dict[str, Any] = {}
    for variant in ("noised", "reconstructed", "baseline", "generated"):
        subset = [r for r in rows if r["variant"] == variant]
        if not subset:
            continue
        toks = [list(r["tokens"]) for r in subset]
        n = len(toks)
        orphan = [count_orphan_holds(t) for t in toks]
        entry = {
            "n": n,
            "with_mask": int(sum(1 for t in toks if MASK in t)),
            "mask_tokens_total": int(sum(t.count(MASK) for t in toks)),
            "decodable": int(sum(1 for t in toks if _decodable(t))),
            "decodable_rate": _ratio(sum(1 for t in toks if _decodable(t)), n),
            "orphan_hold_total": int(sum(orphan)),
            "orphan_hold_segments": int(sum(1 for c in orphan if c > 0)),
            "orphan_hold_segment_rate": _ratio(sum(1 for c in orphan if c > 0), n),
            "metrics_applicable": variant != "noised",
        }
        if variant == "noised":
            entry["note"] = ("带噪输入按设计含 MASK，不可解码；孤立 HOLD 计数据为掩码导致的假象，"
                             "不作为生成质量指标。")
        out[variant] = entry
    return out
