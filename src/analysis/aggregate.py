# -*- coding: utf-8 -*-
"""C 特征与统计 · 逐样本特征表、按曲汇总、噪声梯度与模型/基线配对比较。

统计单元（对齐 ``docs/research-plan.md`` §3「样本按曲汇总后再计算整体统计」）：

- 一次「试验」= 一个 ``noise_id`` ≈ (曲目, 目标掩码率, 噪声种子)。
- 同一曲目在同一掩码率下有 2 个噪声种子，属**伪重复**：先按 (曲目, 掩码率, 方法)
  把种子平均掉，得到**按曲**的一个数值，再在曲目层面做整体统计与配对检验。
- 配对比较在同一批曲目上做（模型 vs 基线共享 ``noise_id``，差异可归因于补全方法）。

偏差定义：``deviation = |预测片段特征 − 原曲特征 − 原曲特征|``
即 ``|pred − orig|``；任一侧缺失则偏差缺失，并单独统计有效样本数。
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .features import CONTOUR_FEATURES
from .io import Trial

#: 参与偏差比较的方法（与 ``variant`` 同名）。
METHODS = ("reconstructed", "baseline")

#: 参照角色。
REFERENCE = "original"


# ---------------------------------------------------------------------------
# 逐样本特征表
# ---------------------------------------------------------------------------

#: 逐样本表里从上游记录直接带过来的字段。
META_FIELDS = (
    "run_id", "output_id", "variant", "source_sample_id", "song_id", "group_id",
    "region", "tonic", "meter", "target_mask_rate", "actual_mask_rate",
    "noise_id", "noise_seed", "sample_seed", "t",
)


def record_to_row(record: dict[str, Any], feats: dict[str, Any]) -> dict[str, Any]:
    """把一条上游样本记录与它的特征合成逐样本表的一行。"""
    row = {k: record.get(k) for k in META_FIELDS}
    row["token_length"] = len(record["tokens"])
    row["is_complete"] = 130 not in record["tokens"]
    row.update(feats)
    return row


def per_sample_frame(rows: Sequence[dict[str, Any]], feature_fn) -> pd.DataFrame:
    """对一次运行的全部记录计算特征，返回逐样本 DataFrame。

    ``feature_fn`` 由调用方注入（通常为 ``features.extract_contour_features``），
    便于测试替换。``original`` 记录按 ``source_sample_id`` 只出现一次。
    """
    out = [record_to_row(r, feature_fn(r["tokens"])) for r in rows]
    df = pd.DataFrame(out)
    df = df.sort_values(["variant", "source_sample_id", "target_mask_rate", "noise_id"],
                        na_position="first").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 配对试验的偏差表
# ---------------------------------------------------------------------------

def trial_deviation_frame(trials: Sequence[Trial], feature_fn) -> pd.DataFrame:
    """每个试验一行，含原曲特征、各种方法的预测特征与其偏差。"""
    rows: list[dict[str, Any]] = []
    for tr in trials:
        base = feature_fn(tr.original)
        row: dict[str, Any] = {
            "noise_id": tr.noise_id,
            "source_sample_id": tr.source_sample_id,
            "song_id": tr.song_id,
            "group_id": tr.group_id,
            "region": tr.region,
            "tonic": tr.tonic,
            "meter": tr.meter,
            "target_mask_rate": tr.target_mask_rate,
            "actual_mask_rate": tr.actual_mask_rate,
            "noise_seed": tr.noise_seed,
            "t": tr.t,
            "onset_count_original": base["onset_count"],
            "interval_count_original": base["interval_count"],
            "nonzero_interval_count_original": base["nonzero_interval_count"],
        }
        for f in CONTOUR_FEATURES:
            row[f"{f}_original"] = base[f]
        for method, tokens in (("reconstructed", tr.reconstructed), ("baseline", tr.baseline)):
            pred = feature_fn(tokens)
            row[f"onset_count_{method}"] = pred["onset_count"]
            for f in CONTOUR_FEATURES:
                row[f"{f}_{method}"] = pred[f]
                row[f"absdev_{f}_{method}"] = _abs_dev(base[f], pred[f])
        rows.append(row)
    return pd.DataFrame(rows)


def _abs_dev(a: Any, b: Any) -> float | None:
    """``|a − b|``；任一侧缺失返回 ``None``。"""
    if a is None or b is None:
        return None
    if isinstance(a, float) and math.isnan(a):
        return None
    if isinstance(b, float) and math.isnan(b):
        return None
    return abs(float(a) - float(b))


DEVIATION_COLUMNS = {m: [f"absdev_{f}_{m}" for f in CONTOUR_FEATURES] for m in METHODS}


# ---------------------------------------------------------------------------
# 按曲汇总（先消掉种子伪重复）
# ---------------------------------------------------------------------------

def song_level_frame(dev_df: pd.DataFrame) -> pd.DataFrame:
    """按 (曲目, 掩码率, 方法) 把多个噪声种子平均掉，得到按曲数值。

    返回长表，每行是一个 (song, rate, method) 组合，列含 ``dev_<feature>``
    与该方法自身的 ``<feature>`` 值（按曲均值）。
    """
    keys = ["song_id", "group_id", "region", "tonic", "meter",
            "target_mask_rate", "method"]
    long_rows: list[dict[str, Any]] = []
    for method in METHODS:
        dev_cols = DEVIATION_COLUMNS[method]
        sub = dev_df[["song_id", "group_id", "region", "tonic", "meter",
                      "target_mask_rate"] + dev_cols].copy()
        grouped = sub.groupby(["song_id", "group_id", "region", "tonic", "meter",
                               "target_mask_rate"], dropna=False, sort=True)
        agg = grouped[dev_cols].mean()
        counts = grouped[dev_cols].count()
        agg = agg.reset_index()
        counts = counts.reset_index()
        agg["method"] = method
        for f in CONTOUR_FEATURES:
            col = f"absdev_{f}_{method}"
            agg[f"dev_{f}"] = agg[col]
            agg[f"n_{f}"] = counts[col]
            agg = agg.drop(columns=[col])
        long_rows.append(agg)
    out = pd.concat(long_rows, ignore_index=True)
    return out.sort_values(keys).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 整体统计与配对比较
# ---------------------------------------------------------------------------

def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, seed: int = 20261206,
                 alpha: float = 0.05) -> tuple[float, float] | tuple[None, None]:
    """均值的百分位 bootstrap 置信区间（固定种子，可复跑）。"""
    arr = np.asarray([v for v in values if v is not None and not _isnan(v)], dtype=float)
    if arr.size == 0:
        return (None, None)
    if arr.size == 1:
        return (float(arr[0]), float(arr[0]))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2))
    hi = float(np.quantile(means, 1 - alpha / 2))
    return (lo, hi)


def _isnan(v: Any) -> bool:
    return isinstance(v, float) and math.isnan(v)


def _clean(values) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)
    return arr[~np.isnan(arr)]


def noise_gradient_table(song_df: pd.DataFrame) -> pd.DataFrame:
    """噪声梯度：每种方法 × 每档掩码率 × 每个特征的按曲整体统计。

    每个单元报告有效曲目数、均值、中位数、标准差与均值的 95% bootstrap CI。
    """
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        for rate, rate_df in song_df[song_df["method"] == method].groupby("target_mask_rate"):
            for f in CONTOUR_FEATURES:
                vals = _clean(rate_df[f"dev_{f}"])
                lo, hi = bootstrap_ci(vals)
                rows.append({
                    "method": method,
                    "target_mask_rate": rate,
                    "feature": f,
                    "n_songs": int(vals.size),
                    "mean": float(vals.mean()) if vals.size else None,
                    "median": float(np.median(vals)) if vals.size else None,
                    "std": float(vals.std(ddof=1)) if vals.size > 1 else None,
                    "ci95_low": lo,
                    "ci95_high": hi,
                })
    return pd.DataFrame(rows)


def paired_comparison_table(song_df: pd.DataFrame) -> pd.DataFrame:
    """模型 vs 基线在同一批曲目上的配对比较。

    对每档掩码率与每个特征：取每首曲的 ``model − baseline`` 偏差差，
    报告曲目数、差值中位数/均值、模型更优（偏差更小）的曲目比例、
    Wilcoxon 符号秩检验 p 值，以及差值均值的 95% bootstrap CI。
    """
    rows: list[dict[str, Any]] = []
    model_df = song_df[song_df["method"] == "reconstructed"]
    base_df = song_df[song_df["method"] == "baseline"]
    for rate in sorted(song_df["target_mask_rate"].unique()):
        m = model_df[model_df["target_mask_rate"] == rate].set_index("song_id")
        b = base_df[base_df["target_mask_rate"] == rate].set_index("song_id")
        common = m.index.intersection(b.index)
        for f in CONTOUR_FEATURES:
            col = f"dev_{f}"
            mvals = pd.to_numeric(m.loc[common, col], errors="coerce")
            bvals = pd.to_numeric(b.loc[common, col], errors="coerce")
            ok = mvals.notna() & bvals.notna()
            dm = mvals[ok].to_numpy(dtype=float)
            db = bvals[ok].to_numpy(dtype=float)
            diff = dm - db
            n = int(diff.size)
            p_value = None
            if n >= 10:
                if np.all(diff == 0):
                    p_value = 1.0
                else:
                    try:
                        p_value = float(stats.wilcoxon(dm, db, zero_method="wilcox").pvalue)
                    except ValueError:
                        p_value = None
            lo, hi = bootstrap_ci(diff)
            rows.append({
                "target_mask_rate": rate,
                "feature": f,
                "n_songs_paired": n,
                "median_model": float(np.median(dm)) if n else None,
                "median_baseline": float(np.median(db)) if n else None,
                "median_diff": float(np.median(diff)) if n else None,
                "mean_diff": float(diff.mean()) if n else None,
                "ci95_low": lo,
                "ci95_high": hi,
                "model_better_rate": float((diff < 0).sum() / n) if n else None,
                "wilcoxon_p": p_value,
            })
    return pd.DataFrame(rows)


def descriptive_by_rate(song_df: pd.DataFrame) -> pd.DataFrame:
    """各方法 × 各掩码率下，片段**自身**（非偏差）特征的按曲分布，供报告描述。"""
    return song_df.copy()


# ---------------------------------------------------------------------------
# 真曲基准（训练集 vs 留出）
# ---------------------------------------------------------------------------

def real_feature_baseline(manifest_df: pd.DataFrame) -> pd.DataFrame:
    """按划分统计真实片段的特征分布（有效样本数 + 均值/中位数/分位数）。"""
    rows: list[dict[str, Any]] = []
    for split, sub in manifest_df.groupby("split"):
        for f in CONTOUR_FEATURES:
            vals = _clean(sub[f])
            rows.append({
                "split": split,
                "feature": f,
                "n_fragments": int(len(sub)),
                "n_valid": int(vals.size),
                "valid_rate": float(vals.size / len(sub)) if len(sub) else None,
                "mean": float(vals.mean()) if vals.size else None,
                "median": float(np.median(vals)) if vals.size else None,
                "p05": float(np.quantile(vals, 0.05)) if vals.size else None,
                "p25": float(np.quantile(vals, 0.25)) if vals.size else None,
                "p75": float(np.quantile(vals, 0.75)) if vals.size else None,
                "p95": float(np.quantile(vals, 0.95)) if vals.size else None,
                "std": float(vals.std(ddof=1)) if vals.size > 1 else None,
            })
    return pd.DataFrame(rows)


def feature_summary(df: pd.DataFrame, group_cols: Sequence[str]) -> pd.DataFrame:
    """通用的「按给定列分组 × 每个特征」描述统计，用于生成样本与重建样本对照。"""
    rows: list[dict[str, Any]] = []
    grouper = list(group_cols)
    for key, sub in df.groupby(grouper, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rec = dict(zip(grouper, key))
        for f in CONTOUR_FEATURES:
            vals = _clean(sub[f])
            rec[f"n_valid_{f}"] = int(vals.size)
            rec[f"mean_{f}"] = float(vals.mean()) if vals.size else None
            rec[f"median_{f}"] = float(np.median(vals)) if vals.size else None
            rec[f"valid_rate_{f}"] = float(vals.size / len(sub)) if len(sub) else None
        rows.append(rec)
    return pd.DataFrame(rows)
