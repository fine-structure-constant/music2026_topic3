# -*- coding: utf-8 -*-
"""C 特征与统计 · 旋律轮廓特征提取。

口径严格取自 ``docs/research-plan.md`` §4「特征、PCA 与可视化」首版定义：

- **主指标**基于连续发声起音之间的有符号音程，以半音为单位。
- ``pitch_range`` 音域 = 最高音减最低音；无起音时记为缺失。
- ``mean_abs_interval`` 平均绝对音程，分母为全部相邻起音对。
- ``asc_ratio`` / ``desc_ratio`` 上行/下行比例，分母同为**全部**相邻起音对
  （同音程计入分母但不计入分子，故两者之和 ≤ 1）。
- ``reversal_ratio`` 方向反转比例：先**去除同音程**，再以「相邻非零方向变化次数 /
  可比较的方向对数」计算；可比较方向对数为 0 或 1 时缺失。
- 休止与延音跳过；重复发音仍计作起音。
- 分母为零的指标保留缺失值，并单独报告有效样本数。

本模块是 C 的**独立实现**，不复用 B 的 ``src/model/metrics.py``：两人按同一份
``docs/research-plan.md`` 各自实现，再在 ``tests/`` 与校验报告中逐条对齐，
才能真正起到复核作用。孤立 ``HOLD`` 的清理规则与 ``docs/interfaces.md`` 一致，
并由 ``tests/test_features.py`` 对上游全部样本与 B 的实现做等价断言。
"""

from __future__ import annotations

from typing import Iterable, Sequence

# ---------------------------------------------------------------------------
# 字母表（docs/interfaces.md）
# ---------------------------------------------------------------------------

PITCH_MIN = 0
PITCH_MAX = 127
REST = 128
HOLD = 129
MASK = 130

#: 主指标字段名，顺序即报告表格与图的固定顺序。
CONTOUR_FEATURES = (
    "pitch_range",
    "mean_abs_interval",
    "asc_ratio",
    "desc_ratio",
    "reversal_ratio",
)

#: 需要「有效样本数」的字段。
FEATURE_LABELS = {
    "pitch_range": "音域（半音）",
    "mean_abs_interval": "平均绝对音程（半音）",
    "asc_ratio": "上行比例",
    "desc_ratio": "下行比例",
    "reversal_ratio": "方向反转比例",
}


# ---------------------------------------------------------------------------
# 孤立 HOLD 与有效性
# ---------------------------------------------------------------------------

def count_orphan_holds(tokens: Sequence[int]) -> int:
    """统计孤立 ``HOLD`` 次数：位于首位，或前一个有效发声状态为静音/未起音/``MASK``。"""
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


def clean_orphan_holds_to_rest(tokens: Sequence[int]) -> list[int]:
    """把孤立 ``HOLD`` 解释为 ``REST``（不改动入参），用于特征提取与解码兼容性检查。"""
    out: list[int] = []
    sounding = False
    for tok in tokens:
        if tok == HOLD:
            out.append(HOLD if sounding else REST)
        elif tok == REST or tok == MASK:
            sounding = False
            out.append(tok)
        else:
            sounding = True
            out.append(tok)
    return out


def extract_onsets(tokens: Sequence[int]) -> list[int]:
    """按时间顺序取出所有起音音高（跳过 ``REST``/``HOLD``/``MASK``；同音重复各计一次）。"""
    return [tok for tok in tokens if PITCH_MIN <= tok <= PITCH_MAX]


def is_complete(tokens: Sequence[int]) -> bool:
    """采样是否完整：不含 ``MASK``。"""
    return MASK not in tokens


def is_valid_segment(tokens: Sequence[int]) -> bool:
    """有效片段：完整采样（无 ``MASK``）且解码后至少两次起音。"""
    return is_complete(tokens) and len(extract_onsets(tokens)) >= 2


# ---------------------------------------------------------------------------
# 主指标
# ---------------------------------------------------------------------------

def extract_contour_features(tokens: Sequence[int]) -> dict[str, float | int]:
    """计算一个片段的轮廓特征。

    缺失值统一用 ``None`` 表示（不写 ``NaN``，便于直接落 JSONL/CSV 且不加警告）。
    返回字段除 ``CONTOUR_FEATURES`` 外，还包含支持计数，便于审计每个指标的分母：

    - ``onset_count`` 起音数
    - ``interval_count`` 相邻起音对数 = ``asc``/``desc``/``mean_abs`` 的分母
    - ``nonzero_interval_count`` 去除同音程后的音程数
    - ``comparable_direction_pairs`` = ``max(nonzero_interval_count - 1, 0)``，反转率分母
    - ``unison_count`` 同音程数
    """
    onsets = extract_onsets(tokens)
    n_onsets = len(onsets)

    out: dict[str, float | int] = {
        "onset_count": n_onsets,
        "interval_count": max(n_onsets - 1, 0),
        "nonzero_interval_count": 0,
        "comparable_direction_pairs": 0,
        "unison_count": 0,
        "pitch_range": None,
        "mean_abs_interval": None,
        "asc_ratio": None,
        "desc_ratio": None,
        "reversal_ratio": None,
    }
    if n_onsets == 0:
        return out

    out["pitch_range"] = float(max(onsets) - min(onsets))
    if n_onsets < 2:
        return out

    intervals = [onsets[i + 1] - onsets[i] for i in range(n_onsets - 1)]
    n_pairs = len(intervals)

    out["mean_abs_interval"] = sum(abs(d) for d in intervals) / n_pairs
    out["asc_ratio"] = sum(1 for d in intervals if d > 0) / n_pairs
    out["desc_ratio"] = sum(1 for d in intervals if d < 0) / n_pairs

    nonzero = [d for d in intervals if d != 0]
    out["nonzero_interval_count"] = len(nonzero)
    out["unison_count"] = n_pairs - len(nonzero)

    # 反转率：去除同音程后，相邻非零方向变化次数 / 可比较方向对数
    if len(nonzero) >= 2:
        signs = [d > 0 for d in nonzero]
        changes = sum(1 for i in range(len(signs) - 1) if signs[i] != signs[i + 1])
        comparable = len(signs) - 1
        out["comparable_direction_pairs"] = comparable
        out["reversal_ratio"] = changes / comparable
    return out


def features_for_records(tokens_list: Iterable[Sequence[int]]) -> list[dict[str, float | int]]:
    """批量计算（保持输入顺序）。"""
    return [extract_contour_features(t) for t in tokens_list]


# ---------------------------------------------------------------------------
# 重复核查
# ---------------------------------------------------------------------------

def transposition_key(tokens: Sequence[int]) -> tuple:
    """移调等价键：每个起音减去首个起音音高，``REST``/``HOLD``/``MASK`` 与网格位置保留。"""
    onsets = extract_onsets(tokens)
    base = onsets[0] if onsets else None
    key: list = []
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


def exact_key(tokens: Sequence[int]) -> tuple:
    """完全重复键：原始 token 序列。"""
    return tuple(tokens)
