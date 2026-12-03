# -*- coding: utf-8 -*-
"""直接从 MusicXML 构建 ``songs.jsonl``（单卷）。

``build_all_volumes.py`` 会 import 本模块的 ``parse_musicxml()`` 做多卷批量构建；
本文件也可单独运行，用于只处理一卷或调试。

MusicXML 能提供什么、不能提供什么：

| 字段 | 来源 | 说明 |
|---|---|---|
| ``tokens`` | MusicXML ``<note>`` | 可完全重建 |
| ``meter`` | 上游元数据 | MusicXML ``<time>`` 不可信（见 docs/codec.md §4.4），仅在元数据缺失时参考 |
| ``tonic`` | 上游元数据 | MusicXML ``<key>`` 只有 fifths=0，还原不出 ``1=G`` |
| ``split`` | ✗ | MusicXML 没有任何划分信息，由 ``build_all_volumes.py`` 自切 |
| ``group_id`` | 上游元数据 | 跨卷同名为 ``crossvol:<曲名>`` |
| ``dataset_version`` | ✗ | 外部指定 |

用法::

    python src/data/build_from_musicxml.py \
        --xml-dir "<lyrics-included/sichuan1>" \
        --meta "<sichuan1.jsonl>" \
        --split-manifest data/manifests/sichuan1.jsonl \
        --out /tmp/check
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codec  # noqa: E402

STEP2PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
DATASET_VERSION = "v261103"
KEEP_METERS = ("2/4", "4/4")


# --------------------------------------------------------------------------
# 从 MusicXML 抽取
# --------------------------------------------------------------------------

def parse_musicxml(path: str):
    """解析单个 MusicXML，返回 ``(events, info)``。

    ``events`` 为 ``[(音高token, 时值token), ...]``，与上游 txt 同构：

    - 正确的 tie 合并：仅当「前一音 tie-start、当前音 tie-stop、且音高相同」时合并
    - ``duration <= 0`` 的装饰音跳过（上游 txt 同样跳过）
    - 时值必须能映射到时值 token；映射不了则抛 ``ValueError``
    """
    root = ET.parse(path).getroot()

    divisions = root.find(".//divisions")
    div = int(divisions.text) if divisions is not None else 4
    if div != codec.STEPS_PER_BEAT:
        raise ValueError(f"divisions={div}，本编码要求每四分音符 "
                         f"{codec.STEPS_PER_BEAT} 格")

    beats = root.findtext(".//time/beats")
    beat_type = root.findtext(".//time/beat-type")
    meter = f"{beats}/{beat_type}" if beats and beat_type else None
    fifths = root.findtext(".//key/fifths")

    raw = []  # (pitch_token, duration_steps, tie_start, tie_stop)
    skipped_zero = 0
    for nt in root.iter("note"):
        d = int(nt.findtext("duration") or 0)
        if d <= 0:
            skipped_zero += 1
            continue
        ties = {t.get("type") for t in nt.findall("tie")}
        if nt.find("rest") is not None:
            raw.append((codec.REST_TOKEN, d, False, False))
        else:
            p = nt.find("pitch")
            if p is None:
                skipped_zero += 1
                continue
            midi = 12 * (int(p.findtext("octave")) + 1) + STEP2PC[p.findtext("step")]
            midi += int(p.findtext("alter") or 0)
            raw.append((codec.midi_to_pitch_token(midi), d,
                        "start" in ties, "stop" in ties))

    # 正确合并 tie
    merged = []  # (token, steps, still_tie_start)
    for tok, d, ts, tst in raw:
        if merged and tst and merged[-1][2] and merged[-1][0] == tok:
            merged[-1] = (merged[-1][0], merged[-1][1] + d, False)
        else:
            merged.append((tok, d, ts))

    # 转成事件序列
    events, unmapped = [], []
    for tok, d, _ in merged:
        if d not in codec.STEPS_TO_DUR_TOKEN:
            unmapped.append(d)
            continue
        events.append((tok, codec.STEPS_TO_DUR_TOKEN[d]))

    info = dict(divisions=div, meter=meter, fifths=fifths,
                skipped_zero=skipped_zero, unmapped_durations=unmapped,
                n_raw_notes=len(raw), n_after_tie=len(merged))
    return events, info


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------

def read_meta(path):
    """读上游元数据，只取 MusicXML 拿不到的字段。"""
    meta = {}
    if not path:
        return meta
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            fields = d.get("fields") or {}
            meta[d["id"]] = {
                "group_id": d.get("suggested_split_group"),
                "tonic": (fields.get("tonic") or {}).get("value"),
                "meter": (fields.get("meter") or {}).get("value"),
                "title": d.get("title"),
            }
    return meta


def read_splits_from_manifest(path):
    """从既有清单里取 song_id -> split（MusicXML 本身没有划分信息）。"""
    out = {}
    if not path or not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                d = json.loads(line)
                out.setdefault(d["song_id"], d["split"])
    return out


def build(xml_dir, meta_path, split_manifest, out_dir, split_source):
    meta = read_meta(meta_path)
    splits = read_splits_from_manifest(split_manifest)

    index = {}
    for f in os.listdir(xml_dir):
        if f.endswith(".musicxml"):
            m = re.match(r"^(\d+)_", f)
            if m:
                index[int(m.group(1))] = f

    stats = Counter()
    samples = []
    per_song = Counter()
    reject = Counter()

    for num in sorted(index):
        sid = f"sichuan1:{num}"
        events, info = parse_musicxml(os.path.join(xml_dir, index[num]))
        stats["parsed"] += 1
        stats["skipped_zero"] += info["skipped_zero"]

        # 拍号：优先用上游元数据（与本项目既有产物一致），否则用 MusicXML 声明值
        meter = meta.get(sid, {}).get("meter") or info["meter"]
        if meter not in KEEP_METERS:
            reject[f"拍号={meter}"] += 1
            continue
        if info["unmapped_durations"]:
            reject["时值无法映射到 token"] += 1
            continue

        split = splits.get(sid)
        if split_source == "manifest" and split is None:
            reject["无划分信息"] += 1
            continue
        if split is None:
            split = "train"   # 仅当 split_source=all-train 时

        group_id = meta.get(sid, {}).get("group_id") or sid
        tonic = meta.get(sid, {}).get("tonic")

        windows, rep = codec.encode_song(events, meter)
        stats["grid_steps"] += rep["grid_steps"]
        stats["skipped_left"] += rep["skipped_left_crossing"]
        stats["truncated_right"] += rep["truncated_right"]
        stats["dropped_short"] += rep["dropped_short_tail"]
        if not windows:
            reject["不足一个窗口"] += 1
            continue

        for k, w in enumerate(windows):
            samples.append({
                "sample_id": f"{sid}:w{k}",
                "song_id": sid,
                "group_id": group_id,
                "dataset_version": DATASET_VERSION,
                "split": split,
                "start_step": w["start_step"],
                "steps_per_beat": codec.STEPS_PER_BEAT,
                "meter": meter,
                "tokens": w["tokens"],
                "tonic": tonic,
                "bar_steps": rep["bar_steps"],
            })
            per_song[sid] += 1

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "songs.jsonl")
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for s in samples:
            fh.write(json.dumps(s, ensure_ascii=False) + "\n")

    return dict(
        xml_files=len(index),
        parsed=stats["parsed"],
        kept_songs=len(per_song),
        samples=len(samples),
        skipped_zero_duration_notes=stats["skipped_zero"],
        grid_steps=stats["grid_steps"],
        skipped_left_crossing=stats["skipped_left"],
        truncated_right=stats["truncated_right"],
        dropped_short_tail=stats["dropped_short"],
        reject=dict(reject),
        out_path=out_path,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="直接从 MusicXML 构建 songs.jsonl")
    ap.add_argument("--xml-dir", required=True, help="存放 *.musicxml 的目录")
    ap.add_argument("--meta", default=None,
                    help="上游 sichuan1.jsonl（提供 group_id/tonic/meter）")
    ap.add_argument("--split-manifest", default=None,
                    help="既有 songs.jsonl，用于取 song_id -> split")
    ap.add_argument("--split-source", choices=["manifest", "all-train"],
                    default="manifest",
                    help="manifest=沿用既有划分；all-train=全部放进 train")
    ap.add_argument("--out", default="data/manifests_from_xml")
    args = ap.parse_args(argv)

    res = build(args.xml_dir, args.meta, args.split_manifest,
                args.out, args.split_source)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
