# -*- coding: utf-8 -*-
"""C 特征与统计 · 直接可执行入口。

用法（在仓库根目录运行）::

    python -m src.analysis.run_analysis \
        --run-dir results/m3-eval-transformer-13vol \
        --run-dir results/m3-eval-conv1d-13vol \
        --run-dir results/m3-eval-cond-transformer-13vol \
        --manifest-dir data/manifests \
        --out-dir results/c-m3-analysis \
        --data-kind real

M1 联调用 ``fixture``::

    python -m src.analysis.run_analysis \
        --run-dir results/m1-fixture-smoke-eval \
        --manifest-dir data/fixtures/fixture-01.jsonl \
        --out-dir results/c-m1-fixture-analysis \
        --data-kind fixture

只跑统计不画图加 ``--skip-figures``；重画图用 ``--figures-only``（读已落盘的表）。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import aggregate, figures, pca_analysis, quality
from .features import CONTOUR_FEATURES, extract_contour_features
from .io import (
    DEFAULT_MANIFEST_DIR,
    DEFAULT_OUTPUT_DIR,
    REPO_ROOT,
    build_generated,
    build_trials,
    load_manifest_records,
    load_run_samples,
    read_jsonl,
    write_json,
    write_jsonl,
)

#: 判定「主实验」的默认运行与对照运行顺序由命令行决定，第一个即主运行。
BEIJING_TZ = _dt.timezone(_dt.timedelta(hours=8))

#: 报告用的典型案例（来自 B 的 docs/model.md §7），运行时按实际存在的样本过滤。
DEFAULT_EXAMPLE_GOOD = ("tianjin:350:w0", "jilin:655:w0", "jiangsu1:397:w0")
DEFAULT_EXAMPLE_BAD = ("jilin:685:w0",)


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------

def now_beijing() -> str:
    return _dt.datetime.now(BEIJING_TZ).isoformat(timespec="seconds")


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def write_csv(df: pd.DataFrame, path: Path) -> int:
    """落盘 CSV（``utf-8-sig``，便于 Windows 版 Excel 直接打开中文列名）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n")
    return len(df)


def manifest_df_from_paths(manifest_path: Path) -> pd.DataFrame:
    """装载清单：支持目录（全部 ``*.jsonl``）或单个文件。"""
    if manifest_path.is_dir():
        records = load_manifest_records(manifest_path)
    else:
        records = read_jsonl(manifest_path)
    df = pd.DataFrame(records)
    df["token_length"] = df["tokens"].map(len)
    feats = pd.DataFrame([extract_contour_features(r["tokens"]) for r in records])
    # 保留 tokens 列：生成质量核查与 PCA 拟合仍需训练集原始序列
    return pd.concat([df, feats], axis=1)


# ---------------------------------------------------------------------------
# 单个运行的分析
# ---------------------------------------------------------------------------

def analyse_run(run_dir: Path, n_boot: int, seed: int) -> dict[str, Any]:
    """对一个运行做逐样本特征、按曲汇总、噪声梯度与配对比较。"""
    rows = load_run_samples(run_dir)
    run_id = rows[0]["run_id"] if rows else run_dir.name

    per_sample = aggregate.per_sample_frame(rows, extract_contour_features)
    trials = build_trials(rows)
    trial_df = aggregate.trial_deviation_frame(trials, extract_contour_features)
    trial_df.insert(0, "run_id", run_id)
    song_df = aggregate.song_level_frame(trial_df)
    gradient = aggregate.noise_gradient_table(song_df)
    paired = aggregate.paired_comparison_table(song_df)
    gradient.insert(0, "run_id", run_id)
    paired.insert(0, "run_id", run_id)

    return {
        "run_id": run_id,
        "rows": rows,
        "per_sample": per_sample,
        "trials": trials,
        "trial_df": trial_df,
        "song_df": song_df,
        "gradient": gradient,
        "paired": paired,
        "counts": {
            "run_id": run_id,
            "n_records": len(rows),
            "n_trials": len(trials),
            "n_songs": int(trial_df["song_id"].nunique()),
            "n_generated": len(build_generated(rows)),
            "variant_counts": pd.Series([r["variant"] for r in rows]).value_counts().to_dict(),
            "target_mask_rates": sorted({t.target_mask_rate for t in trials}),
            "noise_seeds_per_song_rate": _seeds_per_song_rate(trials),
        },
    }


def _seeds_per_song_rate(trials: Sequence[Any]) -> dict[str, int]:
    """每个 (曲目, 掩码率) 下的噪声种子数分布；用于确认伪重复口径。"""
    from collections import Counter

    c = Counter()
    for tr in trials:
        c[(tr.source_sample_id, tr.target_mask_rate)] += 1
    return dict(sorted(Counter(c.values()).items()))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="C 特征与统计：逐样本特征、噪声梯度、PCA 与生成质量")
    ap.add_argument("--run-dir", action="append", required=True,
                    help="results/<run_id> 目录，可重复；第一个作为主实验")
    ap.add_argument("--manifest-dir", default=str(DEFAULT_MANIFEST_DIR),
                    help="真实数据清单目录或单个 JSONL 文件")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUTPUT_DIR))
    ap.add_argument("--data-kind", choices=("real", "fixture"), default="real")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap 重采样次数")
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--skip-figures", action="store_true")
    ap.add_argument("--figures-only", action="store_true",
                    help="只读已落盘的表重画图，不重算统计")
    ap.add_argument("--examples-good", nargs="*", default=list(DEFAULT_EXAMPLE_GOOD))
    ap.add_argument("--examples-bad", nargs="*", default=list(DEFAULT_EXAMPLE_BAD))
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.figures_only:
        run_dir = Path(args.run_dir[0])
        if not run_dir.is_absolute():
            run_dir = REPO_ROOT / run_dir
        return _redraw_figures(out_dir, fig_dir, run_dir,
                               args.examples_good, args.examples_bad)

    run_dirs = [Path(p) if Path(p).is_absolute() else REPO_ROOT / p for p in args.run_dir]
    for p in run_dirs:
        if not (p / "samples.jsonl").exists():
            print(f"缺少 {p / 'samples.jsonl'}", file=sys.stderr)
            return 2

    manifest_path = Path(args.manifest_dir)
    if not manifest_path.is_absolute():
        manifest_path = REPO_ROOT / manifest_path
    manifest = manifest_df_from_paths(manifest_path)

    outputs: dict[str, int] = {}
    all_gradients, all_paired = [], []
    primary: dict[str, Any] | None = None

    for idx, run_dir in enumerate(run_dirs):
        info = analyse_run(run_dir, args.n_boot, args.seed)
        run_id = info["run_id"]
        print(f"[run] {run_id}: {info['counts']['n_records']} 记录 / "
              f"{info['counts']['n_trials']} 试验 / {info['counts']['n_songs']} 曲")

        if idx == 0:
            primary = info
            outputs[f"features_per_sample.csv"] = write_csv(
                info["per_sample"], out_dir / "features_per_sample.csv")
            outputs[f"features_by_song.csv"] = write_csv(
                info["song_df"], out_dir / "features_by_song.csv")
            outputs[f"features_by_trial_{run_id}.csv"] = write_csv(
                info["trial_df"], out_dir / f"features_by_trial_{run_id}.csv")
        else:
            outputs[f"features_by_trial_{run_id}.csv"] = write_csv(
                info["trial_df"], out_dir / f"features_by_trial_{run_id}.csv")

        outputs[f"noise_gradient_{run_id}.csv"] = write_csv(
            info["gradient"], out_dir / f"noise_gradient_{run_id}.csv")
        outputs[f"paired_comparison_{run_id}.csv"] = write_csv(
            info["paired"], out_dir / f"paired_comparison_{run_id}.csv")
        all_gradients.append(info["gradient"])
        all_paired.append(info["paired"])

    assert primary is not None
    # 合并版（含 run_id 列），方便跨架构对照
    outputs["noise_gradient_all_runs.csv"] = write_csv(
        pd.concat(all_gradients, ignore_index=True), out_dir / "noise_gradient_all_runs.csv")
    outputs["paired_comparison_all_runs.csv"] = write_csv(
        pd.concat(all_paired, ignore_index=True), out_dir / "paired_comparison_all_runs.csv")

    # 真实数据基准
    outputs["real_baseline_features.csv"] = write_csv(
        aggregate.real_feature_baseline(manifest), out_dir / "real_baseline_features.csv")

    # 生成质量
    gen = build_generated(primary["rows"])
    train_tokens = [r["tokens"] for r in manifest.to_dict("records") if r.get("split") == "train"]
    gen_report = quality.generated_quality_report(gen, train_tokens)
    contract = quality.reconstruction_quality_report(primary["rows"])
    write_json(out_dir / "generated_quality.json", gen_report)
    write_json(out_dir / "reconstruction_contract.json", contract)
    outputs["generated_quality.json"] = 1
    outputs["reconstruction_contract.json"] = 1

    # PCA
    train_df = manifest[manifest["split"] == "train"] if "split" in manifest else manifest
    fit = pca_analysis.fit_pca(train_df, CONTOUR_FEATURES)
    score_frames, proj_stats = [], []
    if fit.get("fitted"):
        score_frames.append(pca_analysis.project(
            fit, train_df.sample(n=min(len(train_df), 3000), random_state=args.seed), "train")[0])
        proj_stats.append(pca_analysis.project(
            fit, train_df, "train")[1])
        test_df = manifest[manifest["split"] == "test"]
        if len(test_df):
            sc, st = pca_analysis.project(fit, test_df, "test")
            score_frames.append(sc)
            proj_stats.append(st)
        ps = primary["per_sample"]
        for rate in sorted(ps.loc[ps["variant"] == "reconstructed", "target_mask_rate"].dropna().unique()):
            sub = ps[(ps["variant"] == "reconstructed") & (ps["target_mask_rate"] == rate)]
            sc, st = pca_analysis.project(fit, sub, f"reconstructed@{rate:g}")
            score_frames.append(sc)
            proj_stats.append(st)
        sc, st = pca_analysis.project(fit, ps[ps["variant"] == "generated"], "generated")
        score_frames.append(sc)
        proj_stats.append(st)

        scores = pd.concat([s for s in score_frames if len(s)], ignore_index=True)
        outputs["pca_scores.csv"] = write_csv(scores, out_dir / "pca_scores.csv")
        outputs["pca_loadings.csv"] = write_csv(
            pca_analysis.loadings_frame(fit), out_dir / "pca_loadings.csv")
        write_json(out_dir / "pca_summary.json",
                   pca_analysis.pca_summary(fit, proj_stats))
        outputs["pca_summary.json"] = 1
    else:
        write_json(out_dir / "pca_summary.json", pca_analysis.pca_summary(fit, []))

    # 图
    if not args.skip_figures:
        _make_figures(out_dir, fig_dir, primary, fit, proj_stats, args)
        outputs["figures/*.png"] = len(list(fig_dir.glob("*.png")))

    # 分析清单（凭据）
    manifest_out = {
        "analysis_id": f"c-{args.data_kind}-{primary['run_id']}",
        "generated_at": now_beijing(),
        "data_kind": args.data_kind,
        "primary_run": primary["run_id"],
        "runs": [i for i in args.run_dir],
        "code": {
            "module": "src.analysis.run_analysis",
            "argv": sys.argv[1:] if argv is None else list(argv),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": _package_versions(),
        },
        "config": {
            "features": list(CONTOUR_FEATURES),
            "n_boot": args.n_boot,
            "seed": args.seed,
            "aggregation_unit": "song（同曲同掩码率下多个噪声种子先平均，再做整体统计）",
            "deviation": "|预测 − 原曲|",
        },
        "inputs": _input_hashes(run_dirs, manifest_path),
        "counts": primary["counts"],
        "pca": {
            "fitted": bool(fit.get("fitted")),
            "n_train_used": fit.get("n_train_used"),
            "explained_variance_ratio": fit.get("explained_variance_ratio"),
        },
        "generated_quality": gen_report,
        "outputs": outputs,
    }
    write_json(out_dir / "analysis_manifest.json", manifest_out)
    print(f"\n[done] 输出目录 {out_dir}")
    print(f"  主运行 {primary['run_id']}：{primary['counts']['n_trials']} 试验，"
          f"{primary['counts']['n_songs']} 曲")
    print(f"  生成有效片段率 {gen_report['valid_segment_rate']:.4f}，"
          f"对训练集移调重复 {gen_report['duplicates_vs_train']['transposition_rate']:.4f}")
    return 0


def _package_versions() -> dict[str, str]:
    out = {}
    for name in ("numpy", "pandas", "scipy", "sklearn", "matplotlib"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception:  # pragma: no cover
            out[name] = "未安装"
    return out


def _input_hashes(run_dirs: Sequence[Path], manifest_path: Path) -> list[dict[str, str]]:
    items = []
    for run_dir in run_dirs:
        p = run_dir / "samples.jsonl"
        items.append({"path": _rel(p), "sha256": sha256_of(p)})
    if manifest_path.is_dir():
        for p in sorted(manifest_path.glob("*.jsonl")):
            items.append({"path": _rel(p), "sha256": sha256_of(p)})
    else:
        items.append({"path": _rel(manifest_path), "sha256": sha256_of(manifest_path)})
    return items


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def _make_figures(out_dir: Path, fig_dir: Path, primary: dict[str, Any], fit: dict[str, Any],
                  proj_stats: Sequence[dict[str, Any]], args) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures.plot_noise_gradient(primary["gradient"], fig_dir / "fig1_noise_gradient.png")
    figures.plot_paired_diff(primary["paired"], fig_dir / "fig2_paired_diff.png")

    if fit.get("fitted"):
        scores_path = out_dir / "pca_scores.csv"
        scores = pd.read_csv(scores_path)
        figures.plot_pca_scatter(scores, fit, fig_dir / "fig3_pca_scatter.png")
        figures.plot_pca_loadings(fit, fig_dir / "fig4_pca_loadings.png")

        ps = primary["per_sample"]
        frames = {
            "test": ps[ps["variant"] == "original"],
            "reconstructed@0.25": ps[(ps["variant"] == "reconstructed") & (ps["target_mask_rate"] == 0.25)],
            "reconstructed@0.75": ps[(ps["variant"] == "reconstructed") & (ps["target_mask_rate"] == 0.75)],
            "generated": ps[ps["variant"] == "generated"],
        }
        figures.plot_feature_distributions(frames, fig_dir / "fig5_feature_distributions.png")

    trials = primary["trials"]
    good = [s for s in args.examples_good if any(t.source_sample_id == s for t in trials)]
    bad = [s for s in args.examples_bad if any(t.source_sample_id == s for t in trials)]
    if good:
        figures.plot_contour_examples(trials, fig_dir / "fig6_contour_examples_good.png", good,
                                      "典型较好案例：原曲 / 带噪 / 重建 / 基线 音高轨迹")
    if bad:
        figures.plot_contour_examples(trials, fig_dir / "fig7_contour_examples_fail.png", bad,
                                      "典型失败案例：原曲 / 带噪 / 重建 / 基线 音高轨迹")


def _redraw_figures(out_dir: Path, fig_dir: Path, run_dir: Path,
                    examples_good: Sequence[str], examples_bad: Sequence[str]) -> int:
    """只读已落盘的表与上游 ``samples.jsonl`` 重画全部图。

    用于验证 CONTRIBUTING 的「图表可从指定输入重生成」：
    图 1/2 只依赖 C 的统计表，图 3/5 依赖逐样本特征表，图 4 依赖载荷表，
    图 6/7 需要 token 序列，故从上游 ``samples.jsonl`` 重建配对试验。
    """
    fig_dir.mkdir(parents=True, exist_ok=True)
    gradient_all = pd.read_csv(out_dir / "noise_gradient_all_runs.csv")
    primary_run = gradient_all["run_id"].iloc[0]
    figures.plot_noise_gradient(gradient_all[gradient_all["run_id"] == primary_run],
                                fig_dir / "fig1_noise_gradient.png")
    paired_all = pd.read_csv(out_dir / "paired_comparison_all_runs.csv")
    figures.plot_paired_diff(paired_all[paired_all["run_id"] == primary_run],
                             fig_dir / "fig2_paired_diff.png")

    pca_summary_path = out_dir / "pca_summary.json"
    if pca_summary_path.exists() and (out_dir / "pca_scores.csv").exists():
        summary = json.loads(pca_summary_path.read_text(encoding="utf-8"))
        scores = pd.read_csv(out_dir / "pca_scores.csv")
        if summary.get("fitted"):
            fit_like = {
                "fitted": True,
                "explained_variance_ratio": summary["explained_variance_ratio"],
                "kept_features": summary["kept_features"],
                "components": [[0.0] * len(summary["kept_features"])
                               for _ in summary["explained_variance_ratio"]],
            }
            figures.plot_pca_scatter(scores, fit_like, fig_dir / "fig3_pca_scatter.png")

            loadings = pd.read_csv(out_dir / "pca_loadings.csv")
            comps = []
            for comp in [f"PC{i + 1}" for i in range(len(summary["explained_variance_ratio"]))]:
                sub = loadings[loadings["component"] == comp].set_index("feature")
                comps.append([float(sub.loc[f, "loading"]) for f in summary["kept_features"]])
            fit_like["components"] = comps
            figures.plot_pca_loadings(fit_like, fig_dir / "fig4_pca_loadings.png")

    per_sample_path = out_dir / "features_per_sample.csv"
    if per_sample_path.exists():
        ps = pd.read_csv(per_sample_path)
        frames = {
            "test": ps[ps["variant"] == "original"],
            "reconstructed@0.25": ps[(ps["variant"] == "reconstructed")
                                     & (ps["target_mask_rate"] == 0.25)],
            "reconstructed@0.75": ps[(ps["variant"] == "reconstructed")
                                     & (ps["target_mask_rate"] == 0.75)],
            "generated": ps[ps["variant"] == "generated"],
        }
        figures.plot_feature_distributions(frames, fig_dir / "fig5_feature_distributions.png")

    trials = build_trials(load_run_samples(run_dir))
    good = [s for s in examples_good if any(t.source_sample_id == s for t in trials)]
    bad = [s for s in examples_bad if any(t.source_sample_id == s for t in trials)]
    if good:
        figures.plot_contour_examples(trials, fig_dir / "fig6_contour_examples_good.png", good,
                                      "典型较好案例：原曲 / 带噪 / 重建 / 基线 音高轨迹")
    if bad:
        figures.plot_contour_examples(trials, fig_dir / "fig7_contour_examples_fail.png", bad,
                                      "典型失败案例：原曲 / 带噪 / 重建 / 基线 音高轨迹")
    print(f"[redraw] {fig_dir}：{len(list(fig_dir.glob('*.png')))} 张")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
