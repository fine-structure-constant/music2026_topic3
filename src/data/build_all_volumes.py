# -*- coding: utf-8 -*-
"""多卷（按省份分文件）构建 ``data/manifests/``。

设计要点：

- **每卷一个 JSONL**：``sichuan1.jsonl``、``hainan.jsonl``、``shaanxi1.jsonl``，
  互不干扰，训练时可只取需要的卷。
- **划分自己切**：按 ``group_id`` 分组后 8:1:1，固定随机种子，保证可复现，
  且同一 ``group_id`` 绝不跨 split。
- **跨卷同名曲统一分组**：7 组跨卷同名（送郎、补锅调、车水歌等）在
  全局 ``group_id`` 空间中合并为同一个组，避免异体跨卷泄漏。
- **``datasets.json``** 作为唯一总索引：各卷版本、校验值、统计、划分策略。

用法::

    python src/data/build_all_volumes.py \
        --xml-root "<lyrics-included>" \
        --meta-dir "<metadata/curated>" \
        --out data/manifests
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codec  # noqa: E402
from build_from_musicxml import parse_musicxml  # noqa: E402

DATASET_VERSION = "v261103"
KEEP_METERS = ("2/4", "4/4")
SPLIT_RATIOS = (0.8, 0.1, 0.1)      # train / val / test
SPLIT_SEED = 20261130


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_meta_dir(meta_dir, vols):
    """返回 ``{vol: {song_id: {...}}}``。"""
    out = {}
    for vol in vols:
        p = os.path.join(meta_dir, vol + ".jsonl")
        if not os.path.exists(p):
            continue
        rec = {}
        for line in open(p, encoding="utf-8"):
            if line.strip():
                d = json.loads(line)
                f = d.get("fields") or {}
                rec[d["id"]] = {
                    "group_id": d.get("suggested_split_group") or d["id"],
                    "tonic": (f.get("tonic") or {}).get("value"),
                    "meter": (f.get("meter") or {}).get("value"),
                    "title": (d.get("title") or "").strip(),
                }
        out[vol] = rec
    return out


def assign_splits(group_sizes, ratios=SPLIT_RATIOS, seed=SPLIT_SEED):
    """按 group 切分，尽量贴近目标**片段数**比例。

    ``group_sizes``: ``{group_id: 该组片段数}``。
    分组打乱后贪心放入尚缺比例最大的桶，避免小样本抖动。
    """
    groups = sorted(group_sizes)
    rng = random.Random(seed)
    rng.shuffle(groups)

    total = sum(group_sizes.values())
    target = {s: total * r for s, r in zip(("train", "val", "test"), ratios)}
    got = {s: 0 for s in ("train", "val", "test")}
    out = {}
    for g in groups:
        # 选「当前完成度最低」的桶
        best = max(("train", "val", "test"),
                   key=lambda s: (target[s] - got[s]) / target[s] if target[s] else 0)
        out[g] = best
        got[best] += group_sizes[g]
    return out, got, target


def build_volume(xml_dir, meta, cross_volume_group):
    """解析一卷，返回 ``(samples_by_song, stats)``，尚未分配 split。"""
    index = {}
    for f in os.listdir(xml_dir):
        if f.endswith(".musicxml"):
            m = re.match(r"^(\d+)_", f)
            if m:
                index[int(m.group(1))] = f

    st = Counter()
    samples = []
    per_song = Counter()
    reject = Counter()

    for num in sorted(index):
        vol = os.path.basename(xml_dir)
        sid = f"{vol}:{num}"
        try:
            events, info = parse_musicxml(os.path.join(xml_dir, index[num]))
        except Exception as e:                       # noqa: BLE001
            reject[f"解析失败:{type(e).__name__}"] += 1
            continue
        st["skipped_zero"] += info["skipped_zero"]

        # 拍号策略：以上游元数据为准；元数据为 null **不回退**到 MusicXML 声明值。
        # 理由：MusicXML 的 <time> 已证实不可靠（声明 4/4 但 62.7% 的小节只有 8 格，
        # 实际是 2/4，见 docs/codec.md §4.4）。元数据 null 表示「未识别出拍号」，
        # 回退会把不可信的值当成可信，导致纳入本应剔除的曲目。
        if sid in meta:
            meter = meta[sid]["meter"]
        else:
            meter = None
        if meter not in KEEP_METERS:
            reject[f"拍号={meter}" if meter else "拍号=null"] += 1
            continue
        if info["unmapped_durations"]:
            reject["时值无法映射到 token"] += 1
            continue

        if cross_volume_group:
            group_id = cross_volume_group.get(sid) or meta.get(sid, {}).get("group_id") or sid
        else:
            group_id = meta.get(sid, {}).get("group_id") or sid

        windows, rep = codec.encode_song(events, meter)
        st["grid_steps"] += rep["grid_steps"]
        st["skipped_left"] += rep["skipped_left_crossing"]
        st["truncated_right"] += rep["truncated_right"]
        st["dropped_short"] += rep["dropped_short_tail"]
        if not windows:
            reject["不足一个窗口"] += 1
            continue

        for k, w in enumerate(windows):
            samples.append({
                "sample_id": f"{sid}:w{k}",
                "song_id": sid,
                "group_id": group_id,
                "dataset_version": DATASET_VERSION,
                "split": None,                      # 稍后填
                "start_step": w["start_step"],
                "steps_per_beat": codec.STEPS_PER_BEAT,
                "meter": meter,
                "tokens": w["tokens"],
                "tonic": meta.get(sid, {}).get("tonic"),
                "bar_steps": rep["bar_steps"],
            })
            per_song[sid] += 1

    stats = dict(
        xml_files=len(index),
        kept_songs=len(per_song),
        samples=len(samples),
        skipped_zero_duration_notes=st["skipped_zero"],
        grid_steps=st["grid_steps"],
        skipped_left_crossing=st["skipped_left"],
        truncated_right=st["truncated_right"],
        dropped_short_tail=st["dropped_short"],
        reject=dict(reject),
    )
    return samples, stats


def build_cross_volume_groups(metas):
    """跨卷同名曲合并为同一个 group_id，避免异体跨卷泄漏。"""
    title_map = defaultdict(list)
    for vol, rec in metas.items():
        for sid, m in rec.items():
            if m["title"]:
                title_map[m["title"]].append(sid)
    out = {}
    merged = []
    for title, sids in title_map.items():
        vols = {s.split(":")[0] for s in sids}
        if len(vols) > 1:
            gid = "crossvol:" + title
            for s in sids:
                out[s] = gid
            merged.append({"title": title, "songs": sorted(sids), "group_id": gid})
    return out, sorted(merged, key=lambda x: x["title"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="多卷构建 data/manifests/")
    ap.add_argument("--xml-root", required=True,
                    help="含各卷子目录的根目录")
    ap.add_argument("--meta-dir", required=True, help="curated 元数据目录")
    ap.add_argument("--volumes", nargs="*", default=None,
                    help="卷名列表；默认自动发现 xml-root 下的子目录")
    ap.add_argument("--out", default="data/manifests")
    args = ap.parse_args(argv)

    vols = args.volumes or sorted(
        d for d in os.listdir(args.xml_root)
        if os.path.isdir(os.path.join(args.xml_root, d)))
    print(f"卷: {vols}")

    metas = read_meta_dir(args.meta_dir, vols)
    cross, cross_list = build_cross_volume_groups(metas)
    print(f"跨卷同名组: {len(cross_list)}")

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "splits"), exist_ok=True)

    all_samples = []
    per_vol = {}
    for vol in vols:
        xml_dir = os.path.join(args.xml_root, vol)
        if not os.path.isdir(xml_dir):
            continue
        samples, st = build_volume(xml_dir, metas.get(vol, {}), cross)
        per_vol[vol] = dict(stats=st, samples=samples)
        all_samples.extend(samples)
        print(f"  {vol}: {st['kept_songs']} 曲 -> {st['samples']} 片段")

    # ---- 全局按 group 切分 ----
    gsize = Counter()
    for s in all_samples:
        gsize[s["group_id"]] += 1
    split_of, got, target = assign_splits(gsize)

    for s in all_samples:
        s["split"] = split_of[s["group_id"]]

    # ---- 写每卷文件 ----
    index = {"dataset_version": DATASET_VERSION,
             "generated_by": "src/data/build_all_volumes.py",
             "notes": [
                 "每卷一个 JSONL，训练时可只取需要的卷。",
                 "split 由本脚本按 group_id 8:1:1 切分，随机种子固定，可复现。",
                 "跨卷同名曲合并为同一 group_id（前缀 crossvol:），避免异体跨卷泄漏。",
             ],
             "split_strategy": {
                 "type": "group_stratified_shuffle_greedy",
                 "ratios": dict(zip(("train", "val", "test"), SPLIT_RATIOS)),
                 "seed": SPLIT_SEED,
                 "unit": "group_id",
                 "actual_samples": got,
                 "target_samples": {k: round(v) for k, v in target.items()},
             },
             "cross_volume_groups": cross_list,
             "volumes": {}}

    for vol in vols:
        if vol not in per_vol:
            continue
        samples = per_vol[vol]["samples"]
        path = os.path.join(args.out, f"{vol}.jsonl")
        # newline="\n" 确保在任何平台上都写 LF，使 sha256 与平台无关
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for s in samples:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")

        # 每卷的划分明细
        gs = defaultdict(set)
        for s in samples:
            gs[s["group_id"]].add(s["split"])
        cnt = {sp: {"groups": len({s["group_id"] for s in samples if s["split"] == sp}),
                    "samples": sum(1 for s in samples if s["split"] == sp)}
               for sp in ("train", "val", "test")}
        leak = sum(1 for v in gs.values() if len(v) > 1)
        sp_path = os.path.join(args.out, "splits", f"{vol}.json")
        with open(sp_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump({
                "volume": vol,
                "dataset_version": DATASET_VERSION,
                "group_key": "group_id",
                "counts": cnt,
                "leak_check": {"groups_spanning_multiple_splits_in_volume": leak},
                "groups": {g: sorted(v)[0] for g, v in sorted(gs.items())},
            }, fh, ensure_ascii=False, indent=2)

        index["volumes"][vol] = {
            "songs": per_vol[vol]["stats"]["kept_songs"],
            "samples": len(samples),
            "manifest": f"{vol}.jsonl",
            "manifest_sha256": sha256_of(path),
            "splits": f"splits/{vol}.json",
            "counts": cnt,
            "stats": per_vol[vol]["stats"],
        }

    # 全局交叉校验
    gAll = defaultdict(set)
    for s in all_samples:
        gAll[s["group_id"]].add(s["split"])
    index["global_check"] = {
        "total_samples": len(all_samples),
        "total_groups": len(gAll),
        "groups_spanning_multiple_splits": sum(1 for v in gAll.values() if len(v) > 1),
    }

    with open(os.path.join(args.out, "datasets.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)

    print()
    print(json.dumps({"volumes": {k: {kk: vv for kk, vv in v.items()
                                      if kk in ("songs", "samples", "counts")}
                                  for k, v in index["volumes"].items()},
                      "global_check": index["global_check"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
