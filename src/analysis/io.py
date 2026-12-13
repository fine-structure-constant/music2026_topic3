# -*- coding: utf-8 -*-
"""C 特征与统计 · 输入装载与配对重建表。

本模块只**读**上游产物，不写回 ``data/``、``results/<B 的 run_id>/`` 或任何他人文件。
所有输出由调用方显式指定目录（默认 ``results/c-m3-analysis/``）。

配对口径（``docs/interfaces.md`` · B 到 C/D）：

- 同一次前向加噪产生的 ``noised`` / ``reconstructed`` / ``baseline`` 三类记录共用 ``noise_id``；
- ``original`` 通过 ``source_sample_id`` 回连原样本清单；
- 因此一次「试验（trial）」= 一个 ``noise_id``，可唯一定位
  ``(source_sample_id, target_mask_rate, noise_seed)``。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

#: 仓库根目录（``src/analysis/io.py`` → 上溯两级）。
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MANIFEST_DIR = REPO_ROOT / "data" / "manifests"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "results" / "c-m3-analysis"


# ---------------------------------------------------------------------------
# 基础读写
# ---------------------------------------------------------------------------

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """读 UTF-8 JSONL，跳过空行。"""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    """写 UTF-8 JSONL（``ensure_ascii=False``），返回写出行数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
            n += 1
    return n


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, sort_keys=False)
        f.write("\n")


# ---------------------------------------------------------------------------
# 上游产物装载
# ---------------------------------------------------------------------------

def load_manifest_records(manifest_dir: str | Path = DEFAULT_MANIFEST_DIR) -> list[dict[str, Any]]:
    """装载 ``data/manifests/*.jsonl`` 全部片段记录（按文件名排序，顺序稳定）。"""
    manifest_dir = Path(manifest_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(manifest_dir.glob("*.jsonl")):
        for row in read_jsonl(path):
            row.setdefault("volume", path.stem)
            rows.append(row)
    return rows


def load_run_samples(run_dir: str | Path) -> list[dict[str, Any]]:
    """装载某个 ``results/<run_id>/samples.jsonl``。"""
    return read_jsonl(Path(run_dir) / "samples.jsonl")


def by_variant(rows: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """按 ``variant`` 分组。"""
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        out.setdefault(row["variant"], []).append(row)
    return out


# ---------------------------------------------------------------------------
# 配对试验表
# ---------------------------------------------------------------------------

#: 参与配对重建的四个角色。
RECON_VARIANTS = ("original", "noised", "reconstructed", "baseline")


@dataclass
class Trial:
    """一次配对重建试验：一个 ``noise_id`` 对应的四条记录。"""

    noise_id: str
    source_sample_id: str
    song_id: str | None
    group_id: str | None
    region: str | None
    tonic: str | None
    meter: str | None
    target_mask_rate: float
    actual_mask_rate: float
    noise_seed: int | None
    t: int | None
    tokens: dict[str, list[int]] = field(default_factory=dict)
    output_ids: dict[str, str] = field(default_factory=dict)

    #: 便捷访问：原曲 / 带噪 / 重建 / 基线
    @property
    def original(self) -> list[int]:
        return self.tokens["original"]

    @property
    def noised(self) -> list[int]:
        return self.tokens["noised"]

    @property
    def reconstructed(self) -> list[int]:
        return self.tokens["reconstructed"]

    @property
    def baseline(self) -> list[int]:
        return self.tokens["baseline"]


def build_trials(rows: Sequence[dict[str, Any]]) -> list[Trial]:
    """把一次运行的 ``samples.jsonl`` 还原成配对试验列表。

    只保留四条记录齐全的 ``noise_id``；缺任何一条即视为不完整试验并抛 ``ValueError``，
    避免静默丢样本（否则后续「配对样本数」会对不上）。
    """
    originals = {
        r["source_sample_id"]: r for r in rows if r["variant"] == "original"
    }
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        if row["variant"] in RECON_VARIANTS and row["variant"] != "original":
            grouped.setdefault(row["noise_id"], {})[row["variant"]] = row

    trials: list[Trial] = []
    missing: list[str] = []
    for noise_id, rec in grouped.items():
        absent = [v for v in ("noised", "reconstructed", "baseline") if v not in rec]
        if absent:
            missing.append(f"{noise_id} 缺 {absent}")
            continue
        anchor = rec["noised"]
        src = anchor["source_sample_id"]
        if src not in originals:
            missing.append(f"{noise_id} 的原曲 {src} 不在 original 记录中")
            continue
        orig = originals[src]
        trials.append(Trial(
            noise_id=noise_id,
            source_sample_id=src,
            song_id=orig.get("song_id") or anchor.get("song_id"),
            group_id=orig.get("group_id"),
            region=orig.get("region"),
            tonic=orig.get("tonic"),
            meter=orig.get("meter"),
            target_mask_rate=float(anchor["target_mask_rate"]),
            actual_mask_rate=float(anchor["actual_mask_rate"]),
            noise_seed=anchor.get("noise_seed"),
            t=anchor.get("t"),
            tokens={
                "original": orig["tokens"],
                "noised": anchor["tokens"],
                "reconstructed": rec["reconstructed"]["tokens"],
                "baseline": rec["baseline"]["tokens"],
            },
            output_ids={v: (rec[v]["output_id"] if v != "original" else orig["output_id"])
                        for v in RECON_VARIANTS},
        ))
    if missing:
        raise ValueError(f"配对不完整，共 {len(missing)} 项，前 5 项：{missing[:5]}")
    trials.sort(key=lambda tr: (tr.source_sample_id, tr.target_mask_rate, tr.noise_id))
    return trials


def build_generated(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """取出自由生成记录（``variant == "generated"``），保持原顺序。"""
    return [r for r in rows if r["variant"] == "generated"]
