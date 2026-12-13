# -*- coding: utf-8 -*-
"""C 特征与统计 · PCA。

口径对齐 ``docs/research-plan.md`` §4「PCA」：

1. **先在真实训练片段上**确定零方差列、拟合标准化（``StandardScaler``）与 PCA；
2. **再用同一变换**投影留出真曲、重建与生成样本（不在投影集上重新拟合）；
3. 报告有效参与片段数、各轴解释方差、主要载荷与剔除原因。

缺失值处理：主指标出现缺失（如无起音的片段音域缺失、可比较方向对不足 2 的方向
反转率缺失）时，该片段不进入 PCA，并**分别按组报告剔除数**，不静默丢样本。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .features import CONTOUR_FEATURES


def complete_case_mask(df: pd.DataFrame, feature_names: Sequence[str]) -> np.ndarray:
    """逐行判断该片段的全部特征是否非缺失。"""
    sub = df[list(feature_names)]
    return ~sub.isna().any(axis=1).to_numpy()


def fit_pca(
    train_df: pd.DataFrame,
    feature_names: Sequence[str] = CONTOUR_FEATURES,
    n_components: int | None = None,
) -> dict[str, Any]:
    """在真实训练片段上拟合标准化与 PCA。

    返回 dict：``scaler``、``pca``、``kept_features``（去掉零方差后的列）、
    ``zero_variance``（被剔除的列）、``n_train_rows``、``n_train_used``、
    ``explained_variance_ratio`` 等。
    """
    feature_names = list(feature_names)
    mask = complete_case_mask(train_df, feature_names)
    used = train_df.loc[mask, feature_names].astype(float)
    dropped_missing = int((~mask).sum())

    # 零方差列（在参与拟合的样本上判定）
    variances = used.var(ddof=0)
    zero_variance = [c for c in feature_names if variances.get(c, 0.0) == 0.0]
    kept = [c for c in feature_names if c not in zero_variance]

    info: dict[str, Any] = {
        "n_train_rows": int(len(train_df)),
        "n_train_used": int(len(used)),
        "n_train_dropped_missing": dropped_missing,
        "zero_variance_features": zero_variance,
        "kept_features": kept,
        "feature_names_requested": feature_names,
        "n_components_requested": n_components,
    }
    if len(kept) < 2 or len(used) < 2:
        info.update({"fitted": False, "reason": "可用特征或样本不足两个"})
        return info

    X = used[kept].to_numpy(dtype=float)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    max_comp = min(len(kept), Xs.shape[0])
    k = max_comp if n_components is None else min(int(n_components), max_comp)
    pca = PCA(n_components=k, svd_solver="full")
    pca.fit(Xs)

    info.update({
        "fitted": True,
        "scaler": scaler,
        "pca": pca,
        "mean": {c: float(m) for c, m in zip(kept, scaler.mean_)},
        "scale": {c: float(s) for c, s in zip(kept, scaler.scale_)},
        "n_components": int(k),
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "cumulative_variance_ratio": [float(v) for v in
                                      np.cumsum(pca.explained_variance_ratio_)],
        "singular_values": [float(v) for v in pca.singular_values_],
        "components": pca.components_.tolist(),
        "train_feature_summary": {
            c: {
                "mean": float(used[c].mean()),
                "std": float(used[c].std(ddof=0)),
                "min": float(used[c].min()),
                "max": float(used[c].max()),
            } for c in kept
        },
    })
    return info


def project(fit: dict[str, Any], df: pd.DataFrame, label: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """用已拟合的变换投影一组片段，返回 (分数表, 剔除统计)。

    分数表保留原行的 ``song_id``/``group_id`` 等标识列（若存在），便于回连。
    """
    kept = fit["kept_features"]
    mask = complete_case_mask(df, kept)
    stats = {
        "label": label,
        "n_rows": int(len(df)),
        "n_used": int(mask.sum()),
        "n_dropped_missing": int((~mask).sum()),
    }
    id_cols = [c for c in ("source_sample_id", "song_id", "group_id", "region",
                           "tonic", "meter", "target_mask_rate", "variant", "noise_id")
               if c in df.columns]
    if not mask.any():
        return pd.DataFrame(columns=id_cols + ["PC1", "PC2"]), stats

    sub = df.loc[mask]
    X = sub[kept].to_numpy(dtype=float)
    Xs = fit["scaler"].transform(X)
    scores = fit["pca"].transform(Xs)

    out = sub[id_cols].reset_index(drop=True).copy()
    for i in range(scores.shape[1]):
        out[f"PC{i + 1}"] = scores[:, i]
    out["group"] = label
    return out, stats


def loadings_frame(fit: dict[str, Any]) -> pd.DataFrame:
    """载荷表：特征 × 主成分。"""
    if not fit.get("fitted"):
        return pd.DataFrame()
    rows = []
    for i, comp in enumerate(fit["components"]):
        for feat, w in zip(fit["kept_features"], comp):
            rows.append({"component": f"PC{i + 1}", "feature": feat, "loading": float(w)})
    return pd.DataFrame(rows)


def pca_summary(fit: dict[str, Any], projections: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """汇总 PCA 的关键数字，直接作为报告与 ``run.json`` 的凭据。"""
    if not fit.get("fitted"):
        return {"fitted": False, "reason": fit.get("reason")}
    return {
        "fitted": True,
        "n_train_rows": fit["n_train_rows"],
        "n_train_used": fit["n_train_used"],
        "n_train_dropped_missing": fit["n_train_dropped_missing"],
        "zero_variance_features": fit["zero_variance_features"],
        "kept_features": fit["kept_features"],
        "n_components": fit["n_components"],
        "explained_variance_ratio": fit["explained_variance_ratio"],
        "cumulative_variance_ratio": fit["cumulative_variance_ratio"],
        "scaler_mean": fit["mean"],
        "scaler_scale": fit["scale"],
        "projections": list(projections),
    }
