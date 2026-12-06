# -*- coding: utf-8 -*-
"""数据清单加载、接口校验与 PyTorch Dataset 封装。"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from src.model.constants import (
    CLEAN_VOCAB_SIZE,
    MASK,
    METER_TO_ID,
    NULL_COND_ID,
    REGION_TO_ID,
    SEQ_LEN,
    VALID_SPLITS,
    extract_region,
    extract_volume,
)

REQUIRED_SAMPLE_FIELDS = (
    "sample_id",
    "song_id",
    "group_id",
    "dataset_version",
    "split",
    "start_step",
    "steps_per_beat",
    "meter",
    "tokens",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_manifest_files(
    data_path: str | Path,
    volumes: str | list[str] = "all",
) -> tuple[list[Path], str]:
    """解析输入数据路径，返回 ``(jsonl 文件列表, data_kind)``。

    - 若 ``data_path`` 是单个 ``.jsonl`` 文件：若是 fixture 路径或记录标了 ``fixture``，返回 ``fixture``；
    - 若 ``data_path`` 是目录（如 ``data/manifests``）：按 ``volumes`` 加载全部或指定卷 JSONL。
    """
    p = Path(data_path)
    if not p.exists():
        raise FileNotFoundError(f"数据路径不存在：{p}")

    if p.is_file():
        data_kind = "fixture" if "fixture" in p.name.lower() or "fixtures" in p.parts else "real"
        return [p], data_kind

    if not p.is_dir():
        raise ValueError(f"不支持的数据路径类型：{p}")

    if volumes == "all":
        files = sorted(p.glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"目录 {p} 下未找到任何 .jsonl 文件")
        return files, "real"

    if isinstance(volumes, str):
        vol_list = [v.strip() for v in volumes.split(",") if v.strip()]
    else:
        vol_list = list(volumes)

    files = []
    for vol in vol_list:
        fp = p / f"{vol}.jsonl"
        if not fp.exists():
            raise FileNotFoundError(f"未找到卷清单：{fp}")
        files.append(fp)
    return files, "real"


def validate_clean_record(rec: dict[str, Any], source_file: str = "") -> None:
    """严格校验单条干净输入记录符合 ``docs/interfaces.md`` 约定。"""
    for field in REQUIRED_SAMPLE_FIELDS:
        if field not in rec:
            raise ValueError(f"{source_file} 缺少必填字段 {field!r}：{rec.get('sample_id')}")

    split = rec["split"]
    if split not in VALID_SPLITS:
        raise ValueError(f"{source_file} 非法 split={split!r}（sample_id={rec['sample_id']}）")

    tokens = rec["tokens"]
    if not isinstance(tokens, list) or len(tokens) != SEQ_LEN:
        raise ValueError(
            f"{source_file} tokens 长度应为 {SEQ_LEN}，实得 {len(tokens) if isinstance(tokens, list) else type(tokens)}"
        )

    for idx, tok in enumerate(tokens):
        if not isinstance(tok, int) or isinstance(tok, bool):
            raise ValueError(f"{source_file} sample={rec['sample_id']} pos={idx} token 非整数：{tok!r}")
        if tok == MASK:
            raise ValueError(f"{source_file} 干净输入中不应含 MASK(130)：sample={rec['sample_id']} pos={idx}")
        if not (0 <= tok < CLEAN_VOCAB_SIZE):
            raise ValueError(
                f"{source_file} sample={rec['sample_id']} pos={idx} token 越界：{tok}（应在 0..{CLEAN_VOCAB_SIZE - 1}）"
            )


def load_records(
    data_path: str | Path,
    volumes: str | list[str] = "all",
    repo_root: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取全部记录，校验接口字段与跨划分 group 零泄漏，并返回元数据摘要。"""
    files, inferred_kind = resolve_manifest_files(data_path, volumes=volumes)
    root = Path(repo_root).resolve() if repo_root is not None else None

    records: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()
    group_splits: dict[str, set[str]] = defaultdict(set)
    split_counts: Counter[str] = Counter()
    split_songs: dict[str, set[str]] = defaultdict(set)
    split_groups: dict[str, set[str]] = defaultdict(set)
    dataset_versions: set[str] = set()
    data_kinds: set[str] = set()
    manifest_info: list[dict[str, Any]] = []

    for fp in files:
        file_count = 0
        with fp.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                validate_clean_record(rec, source_file=f"{fp.name}:{line_no}")

                sid = rec["sample_id"]
                if sid in seen_sample_ids:
                    raise ValueError(f"重复 sample_id={sid!r}（文件 {fp.name}:{line_no}）")
                seen_sample_ids.add(sid)

                split = rec["split"]
                gid = rec["group_id"]
                group_splits[gid].add(split)
                split_counts[split] += 1
                split_songs[split].add(rec["song_id"])
                split_groups[split].add(gid)
                dataset_versions.add(str(rec["dataset_version"]))
                if "data_kind" in rec:
                    data_kinds.add(str(rec["data_kind"]))

                vol = extract_volume(rec["song_id"])
                reg = extract_region(rec["song_id"])
                rec["_volume"] = vol
                rec["_region"] = reg
                rec["_region_id"] = REGION_TO_ID.get(reg, NULL_COND_ID) if reg is not None else NULL_COND_ID
                rec["_meter_id"] = METER_TO_ID.get(rec["meter"], NULL_COND_ID)
                records.append(rec)
                file_count += 1

        rel_path = str(fp.resolve().relative_to(root)) if (root is not None and fp.resolve().is_relative_to(root)) else str(fp)
        manifest_info.append({
            "path": rel_path,
            "sha256": _sha256_file(fp),
            "num_samples": file_count,
        })

    # 验收：同一 group_id 绝不能跨 split（fixture 若全部为 train 自然也满足）
    leaked_groups = [g for g, s in group_splits.items() if len(s) > 1]
    if leaked_groups:
        raise ValueError(f"检测到 {len(leaked_groups)} 个 group_id 跨 split 泄漏：{leaked_groups[:5]}")

    data_kind = "fixture" if ("fixture" in data_kinds or inferred_kind == "fixture") else "real"

    # 若同目录存在 datasets.json，记录其 sha256 作为划分索引凭据
    datasets_index_info = None
    p = Path(data_path)
    idx_file = (p / "datasets.json") if p.is_dir() else (p.parent / "datasets.json")
    if idx_file.exists():
        rel_idx = str(idx_file.resolve().relative_to(root)) if (root is not None and idx_file.resolve().is_relative_to(root)) else str(idx_file)
        datasets_index_info = {
            "path": rel_idx,
            "sha256": _sha256_file(idx_file),
        }

    meta = {
        "data_kind": data_kind,
        "dataset_version": sorted(dataset_versions)[0] if len(dataset_versions) == 1 else sorted(dataset_versions),
        "volumes": volumes if isinstance(volumes, list) else volumes,
        "datasets_index": datasets_index_info,
        "manifests": manifest_info,
        "total_samples": len(records),
        "leaked_groups": 0,
        "splits": {
            sp: {
                "samples": split_counts[sp],
                "songs": len(split_songs[sp]),
                "groups": len(split_groups[sp]),
            }
            for sp in VALID_SPLITS
            if split_counts[sp] > 0
        },
    }
    return records, meta


def filter_records_by_split(records: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    return [r for r in records if r["split"] == split]


class MelodyDataset(Dataset):
    """32 格离散旋律序列 Dataset，附带地域与拍号条件索引。"""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        if not records:
            raise ValueError("MelodyDataset 收到空记录列表")
        self.records = records
        self.tokens = torch.tensor([r["tokens"] for r in records], dtype=torch.long)
        self.region_ids = torch.tensor([r["_region_id"] for r in records], dtype=torch.long)
        self.meter_ids = torch.tensor([r["_meter_id"] for r in records], dtype=torch.long)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "tokens": self.tokens[idx],
            "region_id": self.region_ids[idx],
            "meter_id": self.meter_ids[idx],
        }
