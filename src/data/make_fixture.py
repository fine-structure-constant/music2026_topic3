# -*- coding: utf-8 -*-
"""生成联调用的合成样本 ``data/fixtures/fixture-01.jsonl``。

按 ``docs/interfaces.md`` 的最小交付要求，样本必须能展示：

- ``REST``（休止）
- ``HOLD``（延音）
- **连续两格同音起音**（同音连奏）
- 编码 / 解码 / 再次编码的一致性

样本为人工构造，``data_kind`` 标为 ``fixture``，只用于 M1 联调，
不得作为正文实验结论的依据。
"""

from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import codec  # noqa: E402

FIXTURE_VERSION = "fixture-v1"


def make_cases():
    """构造若干覆盖关键语义的 32 格样例。

    每个用例给出事件序列与期望的格点序列说明，写入 JSONL 前会做往返自检。
    """
    cases = []

    # 1) 基础旋律：D5/E5 八分、C5 四分
    ev = [(25, 3), (26, 3), (24, 5), (25, 3), (26, 3), (24, 5),
          (25, 3), (27, 3), (26, 3), (25, 3), (24, 9)]
    cases.append(dict(
        name="01-basic",
        events=ev,
        note="基础旋律：八分/四分混合，无休止",
    ))

    # 2) 含 REST 与 HOLD
    ev = [(25, 5), (2, 3), (25, 5), (26, 5), (2, 2), (24, 9), (25, 3)]
    cases.append(dict(
        name="02-rest-hold",
        events=ev,
        note="含 REST（休止）与 HOLD（延音）",
    ))

    # 3) 连续两格同音起音（同音连奏）
    ev = [(25, 2), (25, 2), (25, 5), (26, 2), (26, 2), (24, 9), (25, 6), (24, 2), (25, 2)]
    cases.append(dict(
        name="03-repeated-onset",
        events=ev,
        note="连续两格相同音高 token = 同音连奏的两次起音；本样例 23 格，尾部补至 32",
    ))

    # 4) 长休止（超过单个时值 token 可表示的长度，需要拆段）
    ev = [(25, 2), (2, 19), (26, 2), (2, 9)]
    cases.append(dict(
        name="04-long-rest",
        events=ev,
        note="长休止：19 格没有单个时值 token，解码时拆成多段 REST（格点无损）；本样例 28 格",
    ))

    # 5) 以休止开头
    ev = [(2, 5), (25, 3), (26, 3), (24, 5), (25, 3), (26, 3), (24, 5), (25, 5), (2, 5)]
    cases.append(dict(
        name="05-leading-rest",
        events=ev,
        note="以 REST 开头；本样例 28 格",
    ))

    # 6) 以休止结尾
    ev = [(25, 3), (26, 3), (24, 5), (25, 3), (26, 3), (24, 5), (2, 12), (25, 3)]
    cases.append(dict(
        name="06-trailing-rest",
        events=ev,
        note="窗口内有长休止；本样例 29 格",
    ))
    return cases


def pad_to_window(events):
    """把事件序列补足到 32 格。

    不足的部分追加休止事件（必要时拆成多段），使样例满足定长窗口契约。
    返回 ``(padded_events, appended_steps)``。
    """
    have = sum(codec.DUR_TOKEN_TO_STEPS[d] for _, d in events)
    need = codec.WINDOW_STEPS - have
    if need < 0:
        raise ValueError(f"事件序列已有 {have} 格，超过 {codec.WINDOW_STEPS}")
    padded = list(events)
    if need:
        for steps in codec._split_steps(need):
            padded.append((codec.REST_TOKEN, codec.STEPS_TO_DUR_TOKEN[steps]))
    return padded, need


def build(out_path: str):
    records = []
    for case in make_cases():
        events, appended = pad_to_window(case["events"])
        grid = codec.to_grid(events)
        assert len(grid) == codec.WINDOW_STEPS, \
            f"{case['name']}: 网格 {len(grid)} 格，应为 {codec.WINDOW_STEPS}"
        if appended:
            assert grid[-1] == codec.REST, f"{case['name']}: 补位应为休止"
        # 自检：往返
        assert codec.roundtrip_check(grid), f"{case['name']}: 往返失败"
        records.append({
            "sample_id": f"fixture-{case['name']}",
            "song_id": "fixture-song",
            "group_id": "fixture-group",
            "dataset_version": FIXTURE_VERSION,
            "split": "train",
            "start_step": 0,
            "steps_per_beat": codec.STEPS_PER_BEAT,
            "meter": "2/4",
            "tokens": grid,
            "data_kind": "fixture",
            "note": case["note"],
            "padded_steps": appended,
        })

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"写出 {len(records)} 条 fixture 到 {out_path}")
    for r in records:
        print(f"\n--- {r['sample_id']}  ({r['note']}) ---")
        print(f"  tokens : {r['tokens']}")
        print(f"  decoded: {codec.decode_tokens(r['tokens'], readable=True)}")
        print(f"  往返   : {codec.roundtrip_check(r['tokens'])}")
    return records


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/fixtures/fixture-01.jsonl"
    build(out)
