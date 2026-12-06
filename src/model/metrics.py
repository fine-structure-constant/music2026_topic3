# -*- coding: utf-8 -*-
"""B 组自检与模型诊断指标（不替代 C 的正式统计分析，仅用于模型选优、质量核查与交接摘要）。

口径严格对齐 docs/research-plan.md §4 与 docs/interfaces.md：
- 孤立 HOLD（位于起始或 REST/孤立 HOLD 之后）：在原始输出中如实统计次数；
  特征提取与解码测试时将其解释为静音（REST），不改动已落盘的原始序列。
- 旋律轮廓指标：跳过 REST 与 HOLD，连续起音（含同音重复）之间计算有符号半音音程；
  上/下行比例以全部相邻起音对为分母；方向反转率去除同音音程后计算。
- 移调等价重复：每个起音音高减去首个起音音高，保留 REST、HOLD 与精确网格位置。
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any, Iterable

from src.data.codec import from_grid
from src.model.constants import HOLD, MASK, REST


def count_orphan_holds(tokens: list[int]) -> int:
    """统计序列中孤立 ``HOLD`` 的次数（位于首位，或前一个有效发声状态为静音/未起音/MASK）。"""
    orphans = 0
    sounding = False
    for tok in tokens:
        if tok == HOLD:
            if not sounding:
                orphans += 1
        elif tok == REST or tok == MASK:
            sounding = False
        else:
            sounding = True
    return orphans


def clean_orphan_holds_to_rest(tokens: list[int]) -> list[int]:
    """仅用于特征提取或解码兼容性测试：将孤立 HOLD 解释为 REST，不修改原列表。"""
    out: list[int] = []
    sounding = False
    for tok in tokens:
        if tok == HOLD:
            if not sounding:
                out.append(REST)
            else:
                out.append(HOLD)
        elif tok == REST or tok == MASK:
            sounding = False
            out.append(tok)
        else:
            sounding = True
            out.append(tok)
    return out


def extract_onsets(tokens: list[int]) -> list[int]:
    """提取所有发声起音的 MIDI 音高（跳过 REST/HOLD/MASK；同音连奏记为多次起音）。"""
    return [tok for tok in tokens if 0 <= tok <= 127]


def is_valid_segment(tokens: list[int]) -> bool:
    """对齐 research-plan.md §4：完整采样（无 MASK）且至少有两次起音。"""
    if MASK in tokens:
        return False
    return len(extract_onsets(tokens)) >= 2


def is_codec_decodable(tokens: list[int]) -> bool:
    """核查经「孤立 HOLD → REST」规则后能否被 A 的 ``src/data/codec.from_grid`` 正常解码。"""
    if MASK in tokens:
        return False
    cleaned = clean_orphan_holds_to_rest(tokens)
    try:
        from_grid(cleaned, allow_truncated_tail=True)
        return True
    except ValueError:
        return False


def extract_contour_features(tokens: list[int]) -> dict[str, float | int | None]:
    """按 research-plan.md §4 计算片段级旋律轮廓特征。"""
    onsets = extract_onsets(tokens)
    n_onsets = len(onsets)
    if n_onsets == 0:
        return {
            "onset_count": 0,
            "pitch_range": None,
            "mean_abs_interval": None,
            "mean_abs_interval_nonzero": None,
            "asc_ratio": None,
            "desc_ratio": None,
            "reversal_ratio": None,
        }

    pitch_range = float(max(onsets) - min(onsets))
    if n_onsets < 2:
        return {
            "onset_count": n_onsets,
            "pitch_range": pitch_range,
            "mean_abs_interval": None,
            "mean_abs_interval_nonzero": None,
            "asc_ratio": None,
            "desc_ratio": None,
            "reversal_ratio": None,
        }

    intervals = [onsets[i + 1] - onsets[i] for i in range(n_onsets - 1)]
    n_pairs = len(intervals)
    mean_abs_interval = sum(abs(d) for d in intervals) / n_pairs
    asc_ratio = sum(1 for d in intervals if d > 0) / n_pairs
    desc_ratio = sum(1 for d in intervals if d < 0) / n_pairs

    nz_intervals = [d for d in intervals if d != 0]
    mean_abs_interval_nonzero = (
        sum(abs(d) for d in nz_intervals) / len(nz_intervals) if nz_intervals else None
    )
    if len(nz_intervals) >= 2:
        signs = [1 if d > 0 else -1 for d in nz_intervals]
        reversals = sum(1 for i in range(len(signs) - 1) if signs[i + 1] != signs[i])
        reversal_ratio = reversals / (len(signs) - 1)
    else:
        reversal_ratio = None

    return {
        "onset_count": n_onsets,
        "pitch_range": pitch_range,
        "mean_abs_interval": mean_abs_interval,
        "mean_abs_interval_nonzero": mean_abs_interval_nonzero,
        "asc_ratio": asc_ratio,
        "desc_ratio": desc_ratio,
        "reversal_ratio": reversal_ratio,
    }


def transposition_invariant_key(tokens: list[int]) -> tuple[int | str, ...]:
    """对齐 research-plan.md §4：每个起音减去首个起音音高，保留 REST/HOLD 和网格位置。"""
    onsets = extract_onsets(tokens)
    base = onsets[0] if onsets else None
    key: list[int | str] = []
    for tok in tokens:
        if tok == REST:
            key.append("R")
        elif tok == HOLD:
            key.append("H")
        elif tok == MASK:
            key.append("M")
        else:
            key.append(tok - base if base is not None else tok)
    return tuple(key)


def _mean_or_none(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _median_or_none(vals: list[float]) -> float | None:
    return round(float(statistics.median(vals)), 4) if vals else None


def summarize_contour_batch(token_list: Iterable[list[int]]) -> dict[str, Any]:
    feats = [extract_contour_features(toks) for toks in token_list]
    metrics = ("pitch_range", "mean_abs_interval", "asc_ratio", "desc_ratio", "reversal_ratio")
    out: dict[str, Any] = {"n_segments": len(feats)}
    for m in metrics:
        vals = [float(f[m]) for f in feats if f[m] is not None]
        out[m] = {
            "n_valid": len(vals),
            "mean": _mean_or_none(vals),
            "median": _median_or_none(vals),
        }
    return out


def evaluate_samples_records(
    records: list[dict[str, Any]],
    train_tokens_list: list[list[int]] | None = None,
    sample_id_to_song_id: dict[str, str] | None = None,
) -> dict[str, Any]:
    """对一次采样产出的全部记录做综合诊断汇总。"""
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    originals_by_sid: dict[str, dict[str, Any]] = {}
    noised_by_nid: dict[str, dict[str, Any]] = {}

    for rec in records:
        v = rec["variant"]
        by_variant[v].append(rec)
        if v == "original":
            originals_by_sid[rec["source_sample_id"]] = rec
        elif v == "noised":
            noised_by_nid[rec["noise_id"]] = rec

    # 1. 重建对比（按 target_mask_rate 分档，比较 reconstructed vs baseline）
    recon_summary: dict[str, Any] = {}
    contour_keys = ("pitch_range", "mean_abs_interval", "asc_ratio", "desc_ratio", "reversal_ratio")

    mask_rates = sorted({
        round(float(r["target_mask_rate"]), 4)
        for r in by_variant.get("noised", [])
        if r.get("target_mask_rate") is not None
    })

    for rate in mask_rates:
        rate_key = f"{rate:.2f}"
        rate_entry: dict[str, Any] = {}
        noised_here = [
            r for r in by_variant.get("noised", [])
            if round(float(r["target_mask_rate"]), 4) == rate
        ]
        actual_rates = [float(r["actual_mask_rate"]) for r in noised_here]
        rate_entry["n_noised"] = len(noised_here)
        rate_entry["actual_mask_rate_mean"] = _mean_or_none(actual_rates)

        for variant in ("reconstructed", "baseline"):
            recs = [
                r for r in by_variant.get(variant, [])
                if round(float(r["target_mask_rate"]), 4) == rate
            ]
            if not recs:
                continue

            masked_correct = 0
            masked_total = 0
            exact_matches = 0
            orphan_total = 0
            orphan_segs = 0
            valid_segs = 0
            decodable_segs = 0

            # 按 song_id 聚合轮廓绝对误差（遵循 research-plan.md 按曲汇总）
            per_song_abs_err: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

            for r in recs:
                toks = r["tokens"]
                nid = r["noise_id"]
                sid = r["source_sample_id"]
                orig = originals_by_sid.get(sid)
                noised = noised_by_nid.get(nid)

                orph = count_orphan_holds(toks)
                orphan_total += orph
                if orph > 0:
                    orphan_segs += 1
                if is_valid_segment(toks):
                    valid_segs += 1
                if is_codec_decodable(toks):
                    decodable_segs += 1

                if orig is not None and noised is not None:
                    orig_toks = orig["tokens"]
                    noised_toks = noised["tokens"]
                    if toks == orig_toks:
                        exact_matches += 1
                    for a, b, n_tok in zip(toks, orig_toks, noised_toks):
                        if n_tok == MASK:
                            masked_total += 1
                            if a == b:
                                masked_correct += 1

                    f_orig = extract_contour_features(orig_toks)
                    f_pred = extract_contour_features(toks)
                    song_id = (
                        sample_id_to_song_id.get(sid)
                        if sample_id_to_song_id is not None
                        else orig.get("song_id")
                    ) or sid.rsplit(":w", 1)[0]
                    for ck in contour_keys:
                        if f_orig[ck] is not None and f_pred[ck] is not None:
                            per_song_abs_err[ck][song_id].append(abs(float(f_pred[ck]) - float(f_orig[ck])))

            contour_mae_by_song: dict[str, Any] = {}
            for ck in contour_keys:
                song_means = [sum(vs) / len(vs) for vs in per_song_abs_err[ck].values() if vs]
                contour_mae_by_song[ck] = {
                    "n_songs": len(song_means),
                    "mean_mae": _mean_or_none(song_means),
                    "median_mae": _median_or_none(song_means),
                }

            rate_entry[variant] = {
                "n_samples": len(recs),
                "masked_token_acc": round(masked_correct / masked_total, 4) if masked_total > 0 else None,
                "masked_positions_total": masked_total,
                "exact_seq_match_rate": round(exact_matches / len(recs), 4),
                "valid_segment_rate": round(valid_segs / len(recs), 4),
                "codec_decodable_rate": round(decodable_segs / len(recs), 4),
                "orphan_hold_total": orphan_total,
                "orphan_hold_segment_rate": round(orphan_segs / len(recs), 4),
                "contour_mae_by_song": contour_mae_by_song,
            }

        recon_summary[rate_key] = rate_entry

    # 2. 自由生成诊断（有效率、孤立 HOLD、轮廓分布、样本间/对训练集重复率）
    gen_recs = by_variant.get("generated", [])
    gen_summary: dict[str, Any] | None = None
    if gen_recs:
        gen_toks = [r["tokens"] for r in gen_recs]
        n_gen = len(gen_toks)
        valid_count = sum(1 for t in gen_toks if is_valid_segment(t))
        decodable_count = sum(1 for t in gen_toks if is_codec_decodable(t))
        orphan_counts = [count_orphan_holds(t) for t in gen_toks]

        exact_tuples = [tuple(t) for t in gen_toks]
        transp_keys = [transposition_invariant_key(t) for t in gen_toks]

        exact_counter = Counter(exact_tuples)
        transp_counter = Counter(transp_keys)
        within_exact_dup = sum(c - 1 for c in exact_counter.values() if c > 1)
        within_transp_dup = sum(c - 1 for c in transp_counter.values() if c > 1)

        train_exact_dup = None
        train_transp_dup = None
        unseen_token_count = None
        if train_tokens_list is not None:
            train_exact_set = {tuple(t) for t in train_tokens_list}
            train_transp_set = {transposition_invariant_key(t) for t in train_tokens_list}
            train_vocab = {tok for seq in train_tokens_list for tok in seq}
            train_exact_dup = round(sum(1 for k in exact_tuples if k in train_exact_set) / n_gen, 4)
            train_transp_dup = round(sum(1 for k in transp_keys if k in train_transp_set) / n_gen, 4)
            unseen_token_count = sum(1 for seq in gen_toks for tok in seq if tok not in train_vocab)

        gen_summary = {
            "n_generated": n_gen,
            "valid_segment_rate": round(valid_count / n_gen, 4),
            "codec_decodable_rate": round(decodable_count / n_gen, 4),
            "unseen_token_count": unseen_token_count,
            "orphan_hold_total": sum(orphan_counts),
            "orphan_hold_mean_per_seg": round(sum(orphan_counts) / n_gen, 4),
            "orphan_hold_segment_rate": round(sum(1 for c in orphan_counts if c > 0) / n_gen, 4),
            "within_batch_exact_dup_rate": round(within_exact_dup / n_gen, 4),
            "within_batch_transp_dup_rate": round(within_transp_dup / n_gen, 4),
            "vs_train_exact_dup_rate": train_exact_dup,
            "vs_train_transp_dup_rate": train_transp_dup,
            "contour": summarize_contour_batch(gen_toks),
        }

    orig_recs = by_variant.get("original", [])
    orig_contour = summarize_contour_batch([r["tokens"] for r in orig_recs]) if orig_recs else None

    return {
        "counts_by_variant": {k: len(v) for k, v in by_variant.items()},
        "original_contour": orig_contour,
        "reconstruction_by_mask_rate": recon_summary,
        "generated": gen_summary,
    }
