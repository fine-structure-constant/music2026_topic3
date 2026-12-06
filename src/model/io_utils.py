# -*- coding: utf-8 -*-
"""标准输出读写、docs/interfaces.md 契约硬校验与 run.json 实验凭据生成。"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import torch

from src.model.constants import CLEAN_VOCAB_SIZE, INPUT_VOCAB_SIZE, MASK, SEQ_LEN, VALID_VARIANTS

BEIJING_TZ = timezone(timedelta(hours=8))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_info(repo_root: str | Path) -> dict[str, Any]:
    cwd = str(repo_root)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=no"],
                cwd=cwd, text=True, stderr=subprocess.DEVNULL,
            ).strip()
        )
    except Exception:
        commit, branch, dirty = "unknown", "unknown", True
    return {"commit": commit, "branch": branch, "dirty": dirty}


def get_software_versions() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "platform": platform.platform(),
    }


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_jsonl(path: str | Path, records: list[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def validate_samples_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """严格校验一次运行产出的样本清单是否满足 ``docs/interfaces.md`` 全部契约。

    校验内容：
    1. 必填通用字段：``run_id``、``output_id``（运行内唯一）、``variant``、``tokens``（定长 32）；
    2. 类别字段：
       - ``original`` 含 ``source_sample_id``；
       - ``noised`` / ``reconstructed`` / ``baseline`` 含 ``source_sample_id``、``noise_id``、
         ``t``、``target_mask_rate``、``actual_mask_rate``，以及对应的 ``noise_seed`` / ``sample_seed``；
       - ``generated`` 含 ``sample_seed`` 且 ``source_sample_id is None``；
    3. 词表与零掩码：``noised`` 允许 ``0..130`` 且 ``actual_mask_rate`` 与实测 MASK 占比一致；
       其余四类严格在 ``0..129``（零 ``MASK``）；
    4. 配对一致性：同一 ``noise_id`` 下的 ``reconstructed`` 与 ``baseline`` 严格保留
       ``noised`` 的所有非 ``MASK`` 可见位置。
    """
    if not records:
        raise ValueError("样本清单为空")

    seen_output_ids: set[str] = set()
    run_ids: set[str] = set()
    noised_by_id: dict[str, dict[str, Any]] = {}
    paired_children: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        for k in ("run_id", "output_id", "variant", "tokens"):
            if k not in rec:
                raise ValueError(f"第 {idx} 条缺少必填字段 {k!r}")
        run_ids.add(str(rec["run_id"]))
        oid = str(rec["output_id"])
        if oid in seen_output_ids:
            raise ValueError(f"output_id 重复：{oid!r}")
        seen_output_ids.add(oid)

        variant = rec["variant"]
        if variant not in VALID_VARIANTS:
            raise ValueError(f"非法 variant={variant!r}（output_id={oid}）")

        tokens = rec["tokens"]
        if not isinstance(tokens, list) or len(tokens) != SEQ_LEN:
            raise ValueError(f"output_id={oid} tokens 长度非 {SEQ_LEN}")

        if variant == "noised":
            for p_i, tok in enumerate(tokens):
                if not isinstance(tok, int) or not (0 <= tok < INPUT_VOCAB_SIZE):
                    raise ValueError(f"output_id={oid} pos={p_i} 非法 token={tok}")
            for req in ("source_sample_id", "noise_id", "t", "target_mask_rate", "actual_mask_rate", "noise_seed"):
                if req not in rec or rec[req] is None:
                    raise ValueError(f"noised 记录 {oid} 缺少 {req!r}")
            actual = sum(1 for tok in tokens if tok == MASK) / SEQ_LEN
            if abs(actual - float(rec["actual_mask_rate"])) > 1e-6:
                raise ValueError(
                    f"noised 记录 {oid} actual_mask_rate={rec['actual_mask_rate']} 与实测 {actual} 不符"
                )
            nid = str(rec["noise_id"])
            if nid in noised_by_id:
                raise ValueError(f"重复的 noised noise_id={nid!r}")
            noised_by_id[nid] = rec
        else:
            for p_i, tok in enumerate(tokens):
                if not isinstance(tok, int) or not (0 <= tok < CLEAN_VOCAB_SIZE):
                    raise ValueError(
                        f"{variant} 记录 {oid} pos={p_i} 含非法 token={tok}（必须为 0..129 且无 MASK）"
                    )
            if variant == "original":
                if not rec.get("source_sample_id"):
                    raise ValueError(f"original 记录 {oid} 缺少 source_sample_id")
            elif variant in ("reconstructed", "baseline"):
                for req in ("source_sample_id", "noise_id", "t", "target_mask_rate", "actual_mask_rate", "sample_seed"):
                    if req not in rec or rec[req] is None:
                        raise ValueError(f"{variant} 记录 {oid} 缺少 {req!r}")
                paired_children.append(rec)
            elif variant == "generated":
                if rec.get("source_sample_id") is not None:
                    raise ValueError(f"generated 记录 {oid} 的 source_sample_id 须为 null")
                if "sample_seed" not in rec or rec["sample_seed"] is None:
                    raise ValueError(f"generated 记录 {oid} 缺少 sample_seed")

    if len(run_ids) != 1:
        raise ValueError(f"同一次运行文件内出现多个 run_id：{run_ids}")

    # 校验所有 reconstructed / baseline 与对应 noised 的可见位完全一致
    for child in paired_children:
        nid = str(child["noise_id"])
        if nid not in noised_by_id:
            raise ValueError(f"{child['variant']} 记录 {child['output_id']} 引用了不存在的 noise_id={nid!r}")
        parent = noised_by_id[nid]
        if child["source_sample_id"] != parent["source_sample_id"]:
            raise ValueError(f"noise_id={nid} 的 source_sample_id 不一致")
        if int(child["t"]) != int(parent["t"]):
            raise ValueError(f"noise_id={nid} 的时间步 t 不一致")
        for pos, (n_tok, c_tok) in enumerate(zip(parent["tokens"], child["tokens"])):
            if n_tok != MASK and c_tok != n_tok:
                raise ValueError(
                    f"{child['variant']} 记录 {child['output_id']} 在可见位置 pos={pos} "
                    f"改动了原 token（{n_tok} -> {c_tok}）"
                )

    return {
        "valid": True,
        "total_records": len(records),
        "unique_noised_inputs": len(noised_by_id),
        "paired_outputs_checked": len(paired_children),
        "zero_mask_in_outputs": True,
        "visible_positions_preserved": True,
    }


def build_run_manifest(
    *,
    run_id: str,
    stage: str,
    repo_root: str | Path,
    data_meta: dict[str, Any],
    config: dict[str, Any],
    command: str,
    seeds: dict[str, Any],
    status: str,
    outputs: dict[str, Any],
    checkpoint: dict[str, Any] | None = None,
    summary_metrics: dict[str, Any] | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    now_bj = now_utc.astimezone(BEIJING_TZ)
    return {
        "run_id": run_id,
        "stage": stage,
        "timestamp_utc": now_utc.isoformat(),
        "timestamp_beijing": now_bj.isoformat(),
        "git": get_git_info(repo_root),
        "data_kind": data_meta["data_kind"],
        "dataset_version": data_meta["dataset_version"],
        "data_meta": data_meta,
        "config": config,
        "command": command,
        "seeds": seeds,
        "software_versions": get_software_versions(),
        "checkpoint": checkpoint,
        "status": status,
        "outputs": outputs,
        "summary_metrics": summary_metrics,
        "notes": notes or [],
    }
