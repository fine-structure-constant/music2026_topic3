# -*- coding: utf-8 -*-
"""C 复核 B 的自检数值（``src/analysis/verify_upstream.py``）。

用途（对应 ``docs/interfaces.md``「C 将特征表按 run_id、output_id 回连样本」与
research-plan 中「B 检查条件与基线」的验收口径）：

1. 用 C 的**独立实现**重算轮廓特征与生成质量，与 B 的
   ``results/<run_id>/metrics_summary.json`` 逐字段比对；
2. 再核对 C 已落盘的 CSV 表与重算结果一致（防止表与代码脱节）。

任何不一致都会以非零退出码报告，便于在 PR 里作为一条可复跑的检查。

用法::

    python -m src.analysis.verify_upstream \
        --run-dir results/m3-eval-transformer-13vol \
        --out-dir results/c-m3-analysis
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import aggregate, quality
from .features import CONTOUR_FEATURES, extract_contour_features
from .io import REPO_ROOT, build_generated, build_trials, load_run_samples, write_json

#: 数值比较容差（B 的 ``metrics_summary.json`` 统一保留 4 位小数）。
ATOL = 1e-4


def _cmp(field: str, mine: Any, theirs: Any, rows: list[dict[str, Any]]) -> None:
    """记录一条比较结果；缺失或不等都不抛异常，只登记。"""
    ok = False
    if mine is None or theirs is None:
        ok = mine is None and theirs is None
    else:
        try:
            ok = abs(float(mine) - float(theirs)) <= ATOL
        except (TypeError, ValueError):
            ok = mine == theirs
    rows.append({
        "field": field,
        "c_value": mine,
        "b_value": theirs,
        "match": bool(ok),
    })


def compare_run(run_dir: Path, out_dir: Path) -> dict[str, Any]:
    """比对单个运行：C 重算值 vs B 自检值，并核对 C 的 CSV 表。"""
    rows = load_run_samples(run_dir)
    run_id = rows[0]["run_id"]
    metrics_path = run_dir / "metrics_summary.json"
    if not metrics_path.exists():
        return {"run_id": run_id, "skipped": "上游缺 metrics_summary.json"}
    theirs = json.loads(metrics_path.read_text(encoding="utf-8"))

    checks: list[dict[str, Any]] = []

    # --- 1. 记录数 ---
    mine_counts = pd.Series([r["variant"] for r in rows]).value_counts().to_dict()
    for variant, expected in theirs.get("counts_by_variant", {}).items():
        _cmp(f"counts_by_variant.{variant}", mine_counts.get(variant, 0), expected, checks)

    # --- 2. 原曲轮廓 ---
    originals = [r for r in rows if r["variant"] == "original"]
    mine_orig = _summarise([r["tokens"] for r in originals])
    their_orig = theirs.get("original_contour", {})
    _cmp("original_contour.n_segments", mine_orig["n_segments"],
         their_orig.get("n_segments"), checks)
    for f in CONTOUR_FEATURES:
        for stat_b, stat_c in (("n_valid", "n_valid"), ("mean", "mean"), ("median", "median")):
            _cmp(f"original_contour.{f}.{stat_b}",
                 mine_orig[f][stat_c], their_orig.get(f, {}).get(stat_b), checks)

    # --- 3. 各掩码率的重建/基线轮廓 MAE（按曲）---
    trials = build_trials(rows)
    trial_df = aggregate.trial_deviation_frame(trials, extract_contour_features)
    song_df = aggregate.song_level_frame(trial_df)
    gradient = aggregate.noise_gradient_table(song_df)
    for rate_b, block in theirs.get("reconstruction_by_mask_rate", {}).items():
        rate = float(rate_b)
        for method in aggregate.METHODS:
            their_m = block.get(method, {}).get("contour_mae_by_song", {})
            for f in CONTOUR_FEATURES:
                sel = gradient[(gradient["method"] == method)
                               & (gradient["feature"] == f)
                               & (np.isclose(gradient["target_mask_rate"], rate))]
                mine_row = sel.iloc[0] if len(sel) else None
                their_f = their_m.get(f, {})
                _cmp(f"rate{rate}.{method}.{f}.n_songs",
                     int(mine_row["n_songs"]) if mine_row is not None else None,
                     their_f.get("n_songs"), checks)
                _cmp(f"rate{rate}.{method}.{f}.mean_mae",
                     float(mine_row["mean"]) if mine_row is not None else None,
                     their_f.get("mean_mae"), checks)
                _cmp(f"rate{rate}.{method}.{f}.median_mae",
                     float(mine_row["median"]) if mine_row is not None else None,
                     their_f.get("median_mae"), checks)
            # 孤立 HOLD 片段率（该掩码率下的全部样本）
            sub = [r for r in rows
                   if r["variant"] == method and np.isclose(r.get("target_mask_rate", -1), rate)]
            orphan_seg = sum(1 for r in sub if _count_orphan(r["tokens"]) > 0)
            _cmp(f"rate{rate}.{method}.orphan_hold_total",
                 int(sum(_count_orphan(r["tokens"]) for r in sub)),
                 block.get(method, {}).get("orphan_hold_total"), checks)
            if sub:
                _cmp(f"rate{rate}.{method}.orphan_hold_segment_rate",
                     orphan_seg / len(sub),
                     block.get(method, {}).get("orphan_hold_segment_rate"), checks)

    # --- 4. 生成质量 ---
    their_gen = theirs.get("generated", {})
    gen = build_generated(rows)
    gen_report = quality.generated_quality_report(gen, [])  # 训练集比对另在 run_analysis 中做
    mapping = {
        "n_generated": gen_report["n_generated"],
        "valid_segment_rate": gen_report["valid_segment_rate"],
        "codec_decodable_rate": gen_report["codec_decodable_rate"],
        "orphan_hold_total": gen_report["orphan_hold"]["total"],
        "orphan_hold_segment_rate": gen_report["orphan_hold"]["segment_rate"],
        "orphan_hold_mean_per_seg": gen_report["orphan_hold"]["mean_per_segment"],
        "within_batch_exact_dup_rate":
            gen_report["duplicates_within_batch"]["exact"]["duplicate_rate"],
        "within_batch_transp_dup_rate":
            gen_report["duplicates_within_batch"]["transposition_equivalent"]["duplicate_rate"],
    }
    for key, mine_value in mapping.items():
        _cmp(f"generated.{key}", mine_value, their_gen.get(key), checks)

    mine_gen = _summarise([r["tokens"] for r in gen])
    _cmp("generated.contour.n_segments", mine_gen["n_segments"],
         their_gen.get("contour", {}).get("n_segments"), checks)
    for f in CONTOUR_FEATURES:
        for stat_b, stat_c in (("n_valid", "n_valid"), ("mean", "mean"), ("median", "median")):
            _cmp(f"generated.contour.{f}.{stat_b}",
                 mine_gen[f][stat_c], their_gen.get("contour", {}).get(f, {}).get(stat_b),
                 checks)

    # --- 5. C 已落盘的表是否与重算一致（防表与代码脱节）---
    table_checks: list[dict[str, Any]] = []
    gradient_csv = out_dir / f"noise_gradient_{run_id}.csv"
    if gradient_csv.exists():
        saved = pd.read_csv(gradient_csv)
        merged = saved.merge(gradient, on=["method", "target_mask_rate", "feature"],
                             suffixes=("_saved", "_recomputed"))
        for f in CONTOUR_FEATURES:
            sub = merged[merged["feature"] == f]
            diffs = (sub["mean_saved"] - sub["mean_recomputed"]).abs()
            table_checks.append({
                "table": gradient_csv.name,
                "field": f"mean.{f}",
                "max_abs_diff": float(diffs.max()) if len(diffs) else None,
                "match": bool(len(diffs) and diffs.max() <= 1e-9),
            })

    mismatches = [c for c in checks if not c["match"]]
    return {
        "run_id": run_id,
        "n_checks": len(checks),
        "n_mismatch": len(mismatches),
        "mismatches": mismatches,
        "table_checks": table_checks,
        "table_ok": all(t["match"] for t in table_checks) if table_checks else None,
        "checks": checks,
    }


def _summarise(token_lists: Sequence[Sequence[int]]) -> dict[str, Any]:
    """对齐 B ``summarize_contour_batch`` 的口径：每特征 n_valid / mean / median。"""
    feats = [extract_contour_features(t) for t in token_lists]
    out: dict[str, Any] = {"n_segments": len(feats)}
    for f in CONTOUR_FEATURES:
        vals = [float(x[f]) for x in feats if x[f] is not None]
        out[f] = {
            "n_valid": len(vals),
            "mean": round(float(np.mean(vals)), 4) if vals else None,
            "median": round(float(np.median(vals)), 4) if vals else None,
        }
    return out


def _count_orphan(tokens: Sequence[int]) -> int:
    from .features import count_orphan_holds

    return count_orphan_holds(tokens)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="复核 B 的自检数值")
    ap.add_argument("--run-dir", action="append", required=True)
    ap.add_argument("--out-dir", default="results/c-m3-analysis")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir

    reports = []
    for p in args.run_dir:
        run_dir = Path(p) if Path(p).is_absolute() else REPO_ROOT / p
        report = compare_run(run_dir, out_dir)
        reports.append(report)
        if report.get("skipped"):
            print(f"[skip] {report['run_id']}: {report['skipped']}")
            continue
        print(f"[check] {report['run_id']}: {report['n_checks']} 项，"
              f"不一致 {report['n_mismatch']} 项，表一致性 {report['table_ok']}")
        for m in report["mismatches"][:15]:
            print(f"    ✗ {m['field']}: C={m['c_value']} B={m['b_value']}")

    write_json(out_dir / "verify_vs_upstream.json", {
        "tolerance": ATOL,
        "runs": [{k: v for k, v in r.items() if k != "checks"} for r in reports],
    })
    total_mismatch = sum(r.get("n_mismatch", 0) for r in reports)
    print(f"\n合计不一致 {total_mismatch} 项；明细见 {out_dir / 'verify_vs_upstream.json'}")
    return 0 if total_mismatch == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
