# -*- coding: utf-8 -*-
"""多卷清单的验收检查。

逐卷核对接口要求 + 全局划分无泄漏 + 与 MusicXML 逐格对照。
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
REQ_FIELDS = ["sample_id", "song_id", "group_id", "dataset_version",
              "split", "start_step", "steps_per_beat", "meter", "tokens"]


def xml_bar_starts(path):
    """MusicXML 中每个真实小节首格在格点序列中的位置。"""
    root = ET.parse(path).getroot()
    starts, pos = set(), 0
    for m in root.iter("measure"):
        starts.add(pos)
        for nt in m.findall("note"):
            d = int(nt.findtext("duration") or 0)
            if d > 0:
                pos += d
    return starts


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def xml_grid(path):
    """MusicXML -> 格点序列（正确合并 tie，跳过 duration<=0）。"""
    root = ET.parse(path).getroot()
    raw = []
    for nt in root.iter("note"):
        d = int(nt.findtext("duration") or 0)
        if d <= 0:
            continue
        ties = {t.get("type") for t in nt.findall("tie")}
        if nt.find("rest") is not None:
            raw.append((codec.REST_TOKEN, d, False, False))
        else:
            p = nt.find("pitch")
            if p is None:
                continue
            midi = 12 * (int(p.findtext("octave")) + 1) + STEP2PC[p.findtext("step")]
            midi += int(p.findtext("alter") or 0)
            raw.append((codec.midi_to_pitch_token(midi), d,
                        "start" in ties, "stop" in ties))
    merged = []
    for tok, d, ts, tst in raw:
        if merged and tst and merged[-1][2] and merged[-1][0] == tok:
            merged[-1] = (merged[-1][0], merged[-1][1] + d, False)
        else:
            merged.append((tok, d, ts))
    g = []
    for tok, d, _ in merged:
        if tok == codec.REST_TOKEN:
            g.extend([codec.REST] * d)
        else:
            g.append(codec.pitch_token_to_midi(tok))
            g.extend([codec.HOLD] * (d - 1))
    return g


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--xml-root", required=True)
    args = ap.parse_args(argv)

    idx = json.load(open(os.path.join(args.manifests, "datasets.json"),
                         encoding="utf-8"))
    vols = list(idx["volumes"])
    fails = []
    all_s = []

    print("=" * 78)
    print("逐卷检查")
    print("=" * 78)
    for vol in vols:
        p = os.path.join(args.manifests, idx["volumes"][vol]["manifest"])
        S = load(p)
        all_s.extend(S)
        xml_dir = os.path.join(args.xml_root, vol)
        filemap = {}
        for f in os.listdir(xml_dir):
            if f.endswith(".musicxml"):
                m = re.match(r"^(\d+)_", f)
                if m:
                    filemap[int(m.group(1))] = f

        # 字段 / 词表 / 窗口
        bad = []
        if not all(all(k in s for k in REQ_FIELDS) for s in S):
            bad.append("缺字段")
        if not all(s["steps_per_beat"] == 4 for s in S):
            bad.append("steps_per_beat")
        if not all(len(s["tokens"]) == 32 for s in S):
            bad.append("窗口≠32")
        if not all(s["meter"] in ("2/4", "4/4") for s in S):
            bad.append("拍号越界")
        vals = {v for s in S for v in s["tokens"]}
        if not all(0 <= v <= 130 for v in vals):
            bad.append("token 越界")
        if 130 in vals or 0 in vals:
            bad.append("出现 MASK/PAD")
        if len({s["sample_id"] for s in S}) != len(S):
            bad.append("sample_id 重复")
        if not all(s["tokens"][0] != 129 for s in S):
            bad.append("首格 HOLD")
        orphan = sum(1 for s in S for t in [s["tokens"]]
                     for i in range(1, 32) if t[i] == 129 and t[i - 1] == 128)
        if orphan:
            bad.append(f"孤立HOLD={orphan}")

        # 往返
        rt_fail = 0
        for s in S:
            try:
                if codec.to_grid(codec.from_grid(s["tokens"])) != s["tokens"]:
                    rt_fail += 1
            except ValueError:
                try:
                    if codec.to_grid(codec.from_grid(
                            s["tokens"], allow_truncated_tail=True)) != s["tokens"]:
                        rt_fail += 1
                except Exception:                    # noqa: BLE001
                    rt_fail += 1
        if rt_fail:
            bad.append(f"往返失败={rt_fail}")

        # 与 MusicXML 对照（全量）
        by_song = defaultdict(list)
        for s in S:
            by_song[s["song_id"]].append(s)
        xml_bad = 0
        on_barline = 0
        total_win = 0
        for sid, ss in by_song.items():
            num = int(sid.split(":")[1])
            if num not in filemap:
                continue
            xp = os.path.join(xml_dir, filemap[num])
            gx = xml_grid(xp)
            bars = xml_bar_starts(xp)
            for s in ss:
                seg = gx[s["start_step"]:s["start_step"] + 32]
                if seg != s["tokens"]:
                    xml_bad += 1
                total_win += 1
                if s["start_step"] in bars:
                    on_barline += 1
        if xml_bad:
            bad.append(f"与MusicXML不符={xml_bad}")
        bar_pct = 100 * on_barline / total_win if total_win else 0.0

        status = "OK  " if not bad else "FAIL"
        print(f"[{status}] {vol:10} {len(by_song):>4} 曲 {len(S):>5} 片段  "
              f"MusicXML对照 {len(by_song)-xml_bad}/{len(by_song)} 曲  "
              f"真实小节线对齐 {bar_pct:.1f}%")
        if bad:
            print(f"        问题: {bad}")
            fails.append(vol)

    print()
    print("=" * 78)
    print("全局划分")
    print("=" * 78)
    g = defaultdict(set)
    for s in all_s:
        g[s["group_id"]].add(s["split"])
    leak = {k: v for k, v in g.items() if len(v) > 1}
    print(f"  总片段: {len(all_s)}   总 group: {len(g)}")
    print(f"  跨 split 的 group: {len(leak)}")
    if leak:
        fails.append("全局泄漏")
        for k, v in list(leak.items())[:5]:
            print(f"    {k} -> {v}")

    for sp in ("train", "val", "test"):
        n = sum(1 for s in all_s if s["split"] == sp)
        gn = len({s["group_id"] for s in all_s if s["split"] == sp})
        print(f"  {sp:5}: {gn:>4} 组 / {n:>5} 片段 ({100*n/len(all_s):.1f}%)")

    # 跨卷同名组是否同 split
    print()
    print("  跨卷同名组（应落在同一 split）:")
    for cg in idx.get("cross_volume_groups", []):
        sps = {s["split"] for s in all_s if s["group_id"] == cg["group_id"]}
        mark = "OK" if len(sps) <= 1 else "LEAK"
        print(f"    [{mark}] 「{cg['title']}」 {cg['songs']} -> {sps}")
        if len(sps) > 1:
            fails.append(f"跨卷泄漏:{cg['title']}")

    print()
    print("=" * 78)
    print("全部通过" if not fails else f"存在问题: {fails}")
    print("=" * 78)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
