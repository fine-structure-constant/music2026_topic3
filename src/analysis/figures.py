# -*- coding: utf-8 -*-
"""C 特征与统计 · 统计图生成。

所有图都由 ``results/c-m3-analysis/`` 下已落盘的表重画，因此可由指定输入单独重生成
（``docs/research-plan.md`` §4 与 CONTRIBUTING「图表可从指定输入重生成」）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")  # 必须早于 pyplot 导入，保证无显示环境也能出图

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import CONTOUR_FEATURES, FEATURE_LABELS

#: 方法 → 中文图例名。
METHOD_LABELS = {"reconstructed": "扩散模型重建", "baseline": "位置频次基线"}
METHOD_COLORS = {"reconstructed": "#1f77b4", "baseline": "#d62728"}

#: 特征 → 单位后缀（用于坐标轴标题）。
FEATURE_UNITS = {
    "pitch_range": "半音",
    "mean_abs_interval": "半音",
    "asc_ratio": "",
    "desc_ratio": "",
    "reversal_ratio": "",
}

DPI = 160


def setup_style() -> None:
    """统一字体、字号与网格，保证中文与负号正常显示。"""
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "font.family": "sans-serif",
        "axes.unicode_minus": False,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 1：噪声梯度重建曲线
# ---------------------------------------------------------------------------

def plot_noise_gradient(gradient: pd.DataFrame, out_path: Path) -> Path:
    """每种方法在 0.25/0.50/0.75 三档掩码率下的轮廓偏差（均值 ± 95% CI）。"""
    setup_style()
    feats = [f for f in CONTOUR_FEATURES if f in set(gradient["feature"])]
    ncols = 3
    nrows = int(np.ceil(len(feats) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.1 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, feat in zip(axes, feats):
        for method in ("reconstructed", "baseline"):
            sub = gradient[(gradient["method"] == method) & (gradient["feature"] == feat)]
            if sub.empty:
                continue
            sub = sub.sort_values("target_mask_rate")
            x = sub["target_mask_rate"].to_numpy(dtype=float)
            y = sub["mean"].to_numpy(dtype=float)
            lo = sub["ci95_low"].to_numpy(dtype=float)
            hi = sub["ci95_high"].to_numpy(dtype=float)
            ax.plot(x, y, marker="o", ms=5, lw=1.8,
                    color=METHOD_COLORS[method], label=METHOD_LABELS[method])
            ax.fill_between(x, lo, hi, color=METHOD_COLORS[method], alpha=0.15, lw=0)
        ax.set_title(FEATURE_LABELS[feat])
        ax.set_xlabel("目标掩码率")
        unit = FEATURE_UNITS[feat]
        ax.set_ylabel(f"|重建 − 原曲|（{unit}）" if unit else "|重建 − 原曲|（比例）")
        ax.set_xticks([0.25, 0.5, 0.75])
        ax.set_xticklabels(["0.25", "0.50", "0.75"])

    for ax in axes[len(feats):]:
        ax.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("旋律轮廓偏差随掩码率的噪声梯度（按曲汇总，均值 ± 95% bootstrap CI）",
                 fontsize=12)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 图 2：模型 vs 基线配对差
# ---------------------------------------------------------------------------

def plot_paired_diff(paired: pd.DataFrame, out_path: Path) -> Path:
    """同一批曲目上「模型 − 基线」的偏差差（负值表示模型更接近原曲）。"""
    setup_style()
    feats = [f for f in CONTOUR_FEATURES if f in set(paired["feature"])]
    ncols = 3
    nrows = int(np.ceil(len(feats) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.1 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, feat in zip(axes, feats):
        sub = paired[paired["feature"] == feat].sort_values("target_mask_rate")
        x = np.arange(len(sub))
        med = sub["median_diff"].to_numpy(dtype=float)
        lo = sub["ci95_low"].to_numpy(dtype=float)
        hi = sub["ci95_high"].to_numpy(dtype=float)
        err = np.vstack([med - lo, hi - med])
        ax.axhline(0, color="0.4", lw=1, ls="--")
        ax.bar(x, med, width=0.55, color=METHOD_COLORS["reconstructed"], alpha=0.75,
               yerr=np.abs(err), capsize=4,
               error_kw={"lw": 1, "ecolor": "0.25"})
        ax.set_xticks(x)
        ax.set_xticklabels([f"{r:.2f}" for r in sub["target_mask_rate"]])
        ax.set_xlabel("目标掩码率")
        unit = FEATURE_UNITS[feat]
        ax.set_ylabel(f"中位数差（{unit}）" if unit else "中位数差（比例）")
        ax.set_title(FEATURE_LABELS[feat])
        # 标注显著性与模型更优比例
        for xi, (_, row) in zip(x, sub.iterrows()):
            p = row.get("wilcoxon_p")
            better = row.get("model_better_rate")
            tag = []
            if p is not None and not pd.isna(p):
                tag.append("p<0.001" if p < 0.001 else f"p={p:.3f}")
            if better is not None and not pd.isna(better):
                tag.append(f"模型更优 {better * 100:.0f}%")
            if tag:
                ax.annotate("\n".join(tag), (xi, med[xi]), textcoords="offset points",
                            xytext=(0, 14), ha="center", fontsize=7.5, color="0.15",
                            bbox={"facecolor": "white", "alpha": 0.75,
                                  "edgecolor": "none", "pad": 1.2})

    for ax in axes[len(feats):]:
        ax.set_visible(False)
    fig.suptitle("模型相对基线的配对偏差差（<0 表示扩散模型更接近原曲；误差棒为 95% CI）",
                 fontsize=12)
    return _save(fig, out_path)


# ---------------------------------------------------------------------------
# 图 3：PCA 散点 + 原量纲分布
# ---------------------------------------------------------------------------

GROUP_STYLES = {
    "train": ("训练集真曲（抽样显示）", "#9e9e9e", 0.18),
    "test": ("留出真曲", "#111111", 0.85),
    "reconstructed@0.25": ("重建 0.25", "#9ecae1", 0.45),
    "reconstructed@0.5": ("重建 0.50", "#4292c6", 0.45),
    "reconstructed@0.75": ("重建 0.75", "#08519c", 0.45),
    "generated": ("自由生成", "#e6550d", 0.45),
}


def plot_pca_scatter(scores: pd.DataFrame, fit: dict[str, Any], out_path: Path) -> Path:
    """PC1–PC2 散点（按组着色）+ 载荷方向。"""
    setup_style()
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    for group in ["train", "test", "reconstructed@0.25", "reconstructed@0.5",
                  "reconstructed@0.75", "generated"]:
        sub = scores[scores["group"] == group]
        if sub.empty:
            continue
        label, color, alpha = GROUP_STYLES.get(group, (group, None, 0.5))
        ax.scatter(sub["PC1"], sub["PC2"], s=14, c=color, alpha=alpha,
                   edgecolors="none", label=f"{label}（n={len(sub)}）")
    evr = fit.get("explained_variance_ratio", [0, 0])
    ax.set_xlabel(f"PC1（解释方差 {evr[0] * 100:.1f}%）")
    ylab = f"PC2（解释方差 {evr[1] * 100:.1f}%）" if len(evr) > 1 else "PC2"
    ax.set_ylabel(ylab)
    ax.set_title("片段级轮廓特征的 PCA 投影（在训练集真曲上拟合）")
    ax.legend(loc="best", frameon=True, framealpha=0.9, fontsize=8)
    return _save(fig, out_path)


def plot_pca_loadings(fit: dict[str, Any], out_path: Path) -> Path:
    """载荷热图：特征 × 主成分。"""
    setup_style()
    comps = np.asarray(fit["components"], dtype=float)
    kept = fit["kept_features"]
    fig, ax = plt.subplots(figsize=(1.1 * comps.shape[0] + 2.6, 0.55 * len(kept) + 1.8))
    im = ax.imshow(comps, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(comps.shape[0]))
    ax.set_xticklabels([f"PC{i + 1}" for i in range(comps.shape[0])])
    ax.set_yticks(range(len(kept)))
    ax.set_yticklabels([FEATURE_LABELS[f] for f in kept])
    for i in range(len(kept)):
        for j in range(comps.shape[1]):
            ax.text(j, i, f"{comps[i, j]:+.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(comps[i, j]) > 0.6 else "black")
    ax.set_title("PCA 载荷（训练集真曲拟合）")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="载荷")
    return _save(fig, out_path)


def plot_feature_distributions(frames: dict[str, pd.DataFrame], out_path: Path,
                               title: str = "关键轮廓特征的原量纲分布") -> Path:
    """真曲 / 重建 / 生成的原量纲特征分布（小提琴 + 中位数点），与 PCA 并列阅读。"""
    setup_style()
    feats = list(CONTOUR_FEATURES)
    fig, axes = plt.subplots(1, len(feats), figsize=(3.1 * len(feats), 4.4))
    axes = np.atleast_1d(axes)
    names = list(frames)
    positions = np.arange(len(names))
    for ax, feat in zip(axes, feats):
        data = []
        for name in names:
            col = pd.to_numeric(frames[name].get(feat), errors="coerce")
            data.append(col.dropna().to_numpy(dtype=float) if col is not None else np.array([]))
        parts = ax.violinplot([d if d.size else np.array([np.nan]) for d in data],
                              positions=positions, widths=0.8, showextrema=False)
        for body, name in zip(parts["bodies"], names):
            _, color, _ = GROUP_STYLES.get(name, (name, "#1f77b4", 0.5))
            body.set_facecolor(color)
            body.set_alpha(0.55)
        meds = [np.median(d) if d.size else np.nan for d in data]
        ax.plot(positions, meds, "o", color="black", ms=4, zorder=3)
        ax.set_xticks(positions)
        ax.set_xticklabels([GROUP_STYLES.get(n, (n,))[0] for n in names],
                           rotation=32, ha="right", fontsize=8,
                           rotation_mode="anchor")
        unit = FEATURE_UNITS[feat]
        ax.set_ylabel(FEATURE_LABELS[feat] + (f"（{unit}）" if unit else ""))
        ax.set_title(FEATURE_LABELS[feat])
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# 图 4：典型旋律轮廓对照（供报告解释）
# ---------------------------------------------------------------------------

def plot_contour_examples(trials: Sequence[Any], out_path: Path,
                          sample_ids: Sequence[str], title: str) -> Path:
    """同一曲目在 0.25/0.50/0.75 下：原曲 / 带噪 / 重建 的音高轨迹对照。"""
    setup_style()
    by_id = {}
    for tr in trials:
        by_id.setdefault(tr.source_sample_id, tr)

    picked = [sid for sid in sample_ids if sid in by_id]
    if not picked:
        picked = list(by_id)[:len(sample_ids)]
    rates = sorted({tr.target_mask_rate for tr in trials})

    fig, axes = plt.subplots(len(picked), len(rates),
                             figsize=(3.3 * len(rates), 2.5 * len(picked)),
                             squeeze=False)
    for i, sid in enumerate(picked):
        group = [tr for tr in trials if tr.source_sample_id == sid]
        for j, rate in enumerate(rates):
            ax = axes[i][j]
            cand = [tr for tr in group if tr.target_mask_rate == rate]
            if not cand:
                ax.set_visible(False)
                continue
            tr = cand[0]
            _draw_track(ax, tr.original, color="#111111", lw=2.0, label="原曲")
            _draw_track(ax, tr.noised, color="#9e9e9e", lw=1.1, label="带噪")
            _draw_track(ax, tr.reconstructed, color="#1f77b4", lw=1.4, label="重建")
            _draw_track(ax, tr.baseline, color="#d62728", lw=1.1, ls=":", label="基线")
            ax.set_ylim(50, 86)
            ax.set_xlim(0, 31)
            if i == 0:
                ax.set_title(f"掩码率 {rate:.2f}")
            if j == 0:
                ax.set_ylabel(f"{sid}\nMIDI 音高")
            if i == len(picked) - 1:
                ax.set_xlabel("网格位置（1/16 音符）")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(title, fontsize=12)
    return _save(fig, out_path)


def _draw_track(ax, tokens: Sequence[int], color: str, lw: float, label: str | None = None,
                ls: str = "-") -> None:
    """把序列画成音高轨迹：只画起音位置，``REST``/``HOLD``/``MASK`` 留空。"""
    xs = [i for i, tok in enumerate(tokens) if 0 <= tok <= 127]
    ys = [tokens[i] for i in xs]
    ax.plot(xs, ys, ls, color=color, lw=lw, marker="o", ms=2.4, label=label, alpha=0.9)
