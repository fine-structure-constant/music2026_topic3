# -*- coding: utf-8 -*-
"""共享词表常量与条件标签映射（严格对齐 docs/interfaces.md）。"""

from __future__ import annotations

# --------------------------------------------------------------------------
# 序列与词表常量（docs/interfaces.md）
# --------------------------------------------------------------------------

SEQ_LEN = 32
STEPS_PER_BEAT = 4

PITCH_MIN = 0
PITCH_MAX = 127
REST = 128
HOLD = 129
MASK = 130

# 模型预测的干净 token 空间为 0..129（共 130 类），不含 MASK
CLEAN_VOCAB_SIZE = 130
# 模型输入词表为 0..130（共 131 类），含 MASK
INPUT_VOCAB_SIZE = 131

VALID_SPLITS = ("train", "val", "test")
VALID_VARIANTS = ("original", "noised", "reconstructed", "baseline", "generated")

# --------------------------------------------------------------------------
# 条件控制标签映射（0 保留为无条件 NULL，用于 Classifier-Free Guidance）
# --------------------------------------------------------------------------

NULL_COND_ID = 0

VOLUMES = (
    "beijing",
    "guangdong",
    "hainan",
    "hebei1",
    "hebei2",
    "henan",
    "jiangsu1",
    "jiangsu2",
    "jilin",
    "shaanxi1",
    "shanghai",
    "sichuan1",
    "tianjin",
)
VOLUME_TO_ID = {vol: idx + 1 for idx, vol in enumerate(VOLUMES)}
ID_TO_VOLUME = {0: None, **{idx + 1: vol for idx, vol in enumerate(VOLUMES)}}

# 将同一省份的不同分卷归并到同一地域标签（如 hebei1/hebei2 -> hebei）
VOLUME_TO_REGION = {
    "beijing": "beijing",
    "guangdong": "guangdong",
    "hainan": "hainan",
    "hebei1": "hebei",
    "hebei2": "hebei",
    "henan": "henan",
    "jiangsu1": "jiangsu",
    "jiangsu2": "jiangsu",
    "jilin": "jilin",
    "shaanxi1": "shaanxi",
    "shanghai": "shanghai",
    "sichuan1": "sichuan",
    "tianjin": "tianjin",
}

REGIONS = (
    "beijing",
    "guangdong",
    "hainan",
    "hebei",
    "henan",
    "jiangsu",
    "jilin",
    "shaanxi",
    "shanghai",
    "sichuan",
    "tianjin",
)
REGION_TO_ID = {reg: idx + 1 for idx, reg in enumerate(REGIONS)}
ID_TO_REGION = {0: None, **{idx + 1: reg for idx, reg in enumerate(REGIONS)}}
NUM_REGION_CLASSES = len(REGIONS) + 1  # 0=NULL, 1..11=省市

METERS = ("2/4", "4/4")
METER_TO_ID = {m: idx + 1 for idx, m in enumerate(METERS)}
ID_TO_METER = {0: None, **{idx + 1: m for idx, m in enumerate(METERS)}}
NUM_METER_CLASSES = len(METERS) + 1  # 0=NULL, 1=2/4, 2=4/4


def extract_volume(song_id: str) -> str | None:
    """从 ``song_id``（如 ``sichuan1:1``）提取卷名；fixture 返回 None。"""
    if ":" not in song_id:
        return None
    prefix = song_id.split(":", 1)[0]
    return prefix if prefix in VOLUME_TO_ID else None


def extract_region(song_id: str) -> str | None:
    """从 ``song_id`` 提取省级地域名；未知或 fixture 返回 None。"""
    vol = extract_volume(song_id)
    if vol is None:
        return None
    return VOLUME_TO_REGION.get(vol)


def region_to_id(region: str | None) -> int:
    if region is None:
        return NULL_COND_ID
    if region in REGION_TO_ID:
        return REGION_TO_ID[region]
    if region in VOLUME_TO_REGION:
        return REGION_TO_ID[VOLUME_TO_REGION[region]]
    raise ValueError(f"未知地域/卷标签：{region!r}，可选：{REGIONS} 或 {VOLUMES}")


def meter_to_id(meter: str | None) -> int:
    if meter is None:
        return NULL_COND_ID
    if meter not in METER_TO_ID:
        raise ValueError(f"未知拍号标签：{meter!r}，可选：{METERS}")
    return METER_TO_ID[meter]
