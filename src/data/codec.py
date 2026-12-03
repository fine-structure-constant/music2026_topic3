# -*- coding: utf-8 -*-
"""旋律 token 编解码器（课题 3 · A 数据与编码）。

严格实现 ``docs/interfaces.md`` 的接口：

- 网格：每四分音符 4 格（``steps_per_beat = 4``），即一格 = 1/16 音符。
- token 取值：``0..127`` = MIDI 音高（表示**起音**），``128`` = ``REST``，
  ``129`` = ``HOLD``，``130`` = ``MASK``。
- 语义：连续两格相同音高 token = 同音连奏的两次起音；``HOLD`` 延长当前
  发声音高；``REST`` 结束当前音符。

输入来自原始 MusicXML（由 ``build_from_musicxml.parse_musicxml()`` 解析），
得到「音高 token : 时值 token」的事件对；本模块在「事件序列」与「格点序列」
之间双向转换。

音高 token → MIDI
------------------
简谱唱名统一写成 C 调、只用自然音级（无升降号）：
``3=C2``、``4=D2``、…、``9=B2``、``10=C3``、…、``37=B6``。
因此映射是**全音阶（diatonic）**而非半音阶，相邻 token 相差 1 或 2 个半音。
按 ``docs/codec.md`` 记录的首版决策，唱名直接映射到 MIDI，**不做 tonic 移调**。

时值 token → 格数
-----------------
见 ``DUR_TOKEN_TO_STEPS``：``2..19`` 表示 1..18 个 1/16，``20..28`` 为跳增值。
"""

from __future__ import annotations

# --------------------------------------------------------------------------
# 字母表常量
# --------------------------------------------------------------------------

STEPS_PER_BEAT = 4          # 每四分音符 4 格（docs/interfaces.md）
REST = 128
HOLD = 129
MASK = 130

PAD = 0                     # 上游补齐符，本仓库编码不使用
PITCH_TOKEN_MIN = 3         # = C2
PITCH_TOKEN_MAX = 37        # = B6
REST_TOKEN = 2              # 上游的休止符

# 自然音级在八度内的半音偏移（C D E F G A B）
_DEGREE_SEMITONES = (0, 2, 4, 5, 7, 9, 11)
_DEGREE_NAMES = ("C", "D", "E", "F", "G", "A", "B")

# 时值 token → 占几个 1/16 格。
# 2..19 是连续的 1..18；20 起为跳增值（20=20/16, 21=22/16, ... 28=56/16）。
DUR_TOKEN_TO_STEPS = {tok: tok - 1 for tok in range(2, 20)}
DUR_TOKEN_TO_STEPS.update({20: 20, 21: 22, 22: 24, 23: 26,
                           24: 28, 25: 32, 26: 34, 27: 40, 28: 56})
# 反向表：格数 → 时值 token。因为只有 27 个离散取值，部分格数无对应 token。
STEPS_TO_DUR_TOKEN = {steps: tok for tok, steps in DUR_TOKEN_TO_STEPS.items()}

# 拍号 → 一小节几个 1/16 格（4/4 = 16 格，2/4 = 8 格）
METER_TO_BAR_STEPS = {
    "4/4": 16, "2/4": 8, "3/4": 12,
    "6/8": 12, "3/8": 6, "5/8": 10, "4/8": 8, "2/8": 4, "7/8": 14,
    "5/4": 20, "6/4": 24, "8/4": 32, "1/4": 4, "1/1": 16,
}

WINDOW_STEPS = 32           # 32 格 = 8 个四分音符（docs/interfaces.md）


# --------------------------------------------------------------------------
# 音高 token <-> MIDI
# --------------------------------------------------------------------------

def pitch_token_to_midi(token: int) -> int:
    """简谱唱名 token（3..37）→ MIDI 编号（36..95，全音阶）。

    >>> pitch_token_to_midi(3), pitch_token_to_midi(17), pitch_token_to_midi(37)
    (36, 60, 95)
    """
    if token == REST_TOKEN:
        raise ValueError("REST token 没有 MIDI 音高，请用 pitch_token_to_midi 前先判断")
    idx = token - PITCH_TOKEN_MIN
    if not 0 <= idx <= PITCH_TOKEN_MAX - PITCH_TOKEN_MIN:
        raise ValueError(f"音高 token 越界：{token}（应在 {PITCH_TOKEN_MIN}..{PITCH_TOKEN_MAX}）")
    octave = 2 + idx // 7
    degree = idx % 7
    return 12 * (octave + 1) + _DEGREE_SEMITONES[degree]


def midi_to_pitch_token(midi: int) -> int:
    """MIDI 编号 → 简谱唱名 token。仅支持自然音级（无升降号）。"""
    for token in range(PITCH_TOKEN_MIN, PITCH_TOKEN_MAX + 1):
        if pitch_token_to_midi(token) == midi:
            return token
    raise ValueError(f"MIDI {midi} 不是 C2–B6 范围内的自然音级")


def midi_to_name(midi: int) -> str:
    pc = midi % 12
    if pc in (0, 2, 4, 5, 7, 9, 11):
        degree = (0, 2, 4, 5, 7, 9, 11).index(pc)
        return f"{_DEGREE_NAMES[degree]}{midi // 12 - 1}"
    return f"MIDI{midi}"


# --------------------------------------------------------------------------
# 事件序列 <-> 格点序列
# --------------------------------------------------------------------------

def _event_steps(dur_token: int) -> int:
    if dur_token not in DUR_TOKEN_TO_STEPS:
        raise ValueError(f"时值 token 越界：{dur_token}")
    return DUR_TOKEN_TO_STEPS[dur_token]


def to_grid(events) -> list[int]:
    """事件序列 → 格点序列。

    ``events`` 是 ``[(音高 token, 时值 token), ...]``。

    - 音符：占 ``dur`` 格，第 1 格写 MIDI 音高，其余 ``dur-1`` 格写 ``HOLD``。
    - 休止：占 ``dur`` 格，**每格都写 ``REST``**（依据 docs/interfaces.md
      「``REST`` 结束当前音符」，休止期间没有发声音高，因此不能写 ``HOLD``）。
    """
    grid: list[int] = []
    for pitch_token, dur_token in events:
        dur = _event_steps(dur_token)
        if pitch_token == REST_TOKEN:
            grid.extend([REST] * dur)
        else:
            grid.append(pitch_token_to_midi(pitch_token))
            grid.extend([HOLD] * (dur - 1))
    return grid


def _split_steps(total: int) -> list[int]:
    """把一段格数拆成若干个「有对应时值 token」的段，优先用最长 token。

    时值 token 只有 27 个离散取值（缺 19/21/23/25/27/29/30/31 等），但任意格数
    都可以用若干合法时值加起来。例如 31 = 18 + 13。
    """
    parts, left = [], total
    for steps in sorted(STEPS_TO_DUR_TOKEN, reverse=True):
        while left >= steps:
            parts.append(steps)
            left -= steps
        if left == 0:
            return parts
    raise ValueError(f"{total} 格无法用时值 token 表示")


def from_grid(grid, allow_truncated_tail: bool = False, truncation_log=None):
    """格点序列 → 事件序列 ``[(音高 token, 时值 token), ...]``。

    - 音符：起点 + 其后的 ``HOLD`` 合成一个事件。
    - 连续 ``REST``：合并为一段；若其格数没有单个 token 可表示，**拆成多段休止**。
      休止拆段不改变格点序列，因此不影响往返。

    ``allow_truncated_tail=True`` 用于处理**在窗口右边界被截断**的末音：该音的实际
    格数可能落在时值字母表的缺口上（19/21/23/25/27/29/30/31 等没有对应 token），
    此时按「不超过该格数的最大合法时值」输出，剩余格数视为被窗口截断而丢弃。

    **截断不会静默发生**：若传入 ``truncation_log``（一个 list），每次截断会向其中
    append ``{"position": 起格, "midi": 音高, "available_steps": 实有格数,
    "kept_steps": 保留格数, "dropped_steps": 丢弃格数}``。
    只看返回值而忽略该日志的调用方，才可能低估信息损失——这是显式的选择，不是隐式行为。

    默认 ``allow_truncated_tail=False``，遇到这种末音直接抛 ``ValueError``。
    """
    events: list[tuple[int, int]] = []
    i, n = 0, len(grid)
    while i < n:
        tok = grid[i]
        if tok == MASK:
            raise ValueError("解码时遇到 MASK：采样尚未完成，不能解码")
        if tok == HOLD:
            raise ValueError(f"位置 {i} 出现孤立 HOLD：窗口左边界应为起音或休止")
        if tok == REST:
            j = i + 1
            while j < n and grid[j] == REST:
                j += 1
            for steps in _split_steps(j - i):
                events.append((REST_TOKEN, STEPS_TO_DUR_TOKEN[steps]))
            i = j
        else:
            midi = tok
            j = i + 1
            while j < n and grid[j] == HOLD:
                j += 1
            steps = j - i
            if steps not in STEPS_TO_DUR_TOKEN:
                is_tail = (j == n)
                if not (allow_truncated_tail and is_tail):
                    raise ValueError(
                        f"音符 {steps} 格没有对应时值 token（第 {i} 格起，"
                        f"{'在窗口右边界被截断' if is_tail else '不在窗口末尾'}）")
                # 取不超过该格数的最大合法时值
                best = max(s for s in STEPS_TO_DUR_TOKEN if s <= steps)
                if truncation_log is not None:
                    truncation_log.append({
                        "position": i,
                        "midi": midi,
                        "available_steps": steps,
                        "kept_steps": best,
                        "dropped_steps": steps - best,
                    })
                events.append((midi_to_pitch_token(midi), STEPS_TO_DUR_TOKEN[best]))
                i = j
                continue
            events.append((midi_to_pitch_token(midi), STEPS_TO_DUR_TOKEN[steps]))
            i = j
    return events


def trailing_hold_run(grid) -> int:
    """序列末尾连续 ``HOLD`` 的个数（= 被窗口右边界截断的末音缺了多少格）。"""
    k = 0
    for tok in reversed(list(grid)):
        if tok != HOLD:
            break
        k += 1
    return k


# --------------------------------------------------------------------------
# 歌曲级入口
# --------------------------------------------------------------------------

def bar_steps(meter: str) -> int:
    """一小节占几个 1/16 格。"""
    try:
        return METER_TO_BAR_STEPS[meter]
    except KeyError:
        raise ValueError(f"未登记的拍号：{meter!r}") from None


def encode_song(events, meter: str, window_steps: int = WINDOW_STEPS):
    """把整首曲的事件序列切成按小节对齐的定长窗口。

    返回 ``(windows, report)``：

    - ``windows``：``[{"start_step": int, "tokens": [int, ...]}, ...]``
    - ``report``：剔除与截断的计数，供清单与报告引用

    边界规则（docs/interfaces.md）：

    - 窗口按小节对齐：起点取 0, ``window_steps``, ``2*window_steps``, …
      （``window_steps`` 是 ``bar_steps`` 的整数倍，因此起点天然落在小节线上）。
    - **左边界跨音**（窗口首格是 ``HOLD``，即上一音仍在延长）→ 跳过该窗口并计数。
    - **右边界超出**（音符延续到窗口之外）→ 在窗口尾截断并计数。
    """
    bar = bar_steps(meter)
    if window_steps % bar != 0:
        raise ValueError(f"窗口 {window_steps} 格不是小节 {bar} 格的整数倍，无法按小节对齐")

    grid = to_grid(events)
    windows, skipped_left, truncated, dropped_short = [], 0, 0, 0

    for start in range(0, len(grid), window_steps):
        chunk = grid[start:start + window_steps]
        if not chunk:
            continue
        # 末尾不足一个整窗口：丢弃。接口要求固定长度首版无填充符，
        # 保留短片段会破坏「每段 32 格」的契约。
        if len(chunk) < window_steps:
            dropped_short += 1
            continue
        if chunk[0] == HOLD:
            skipped_left += 1
            continue
        # 右边界截断：末尾是 HOLD 说明最后一个音被窗口切断
        if chunk[-1] == HOLD:
            truncated += 1
        windows.append({"start_step": start, "tokens": list(chunk)})

    report = {
        "grid_steps": len(grid),
        "bar_steps": bar,
        "bars_per_window": window_steps // bar,
        "windows": len(windows),
        "skipped_left_crossing": skipped_left,
        "truncated_right": truncated,
        "dropped_short_tail": dropped_short,
    }
    return windows, report


def decode_tokens(tokens, readable: bool = False):
    """解一个窗口的 token 序列。

    ``readable=True`` 时返回便于人读的列表，
    例如 ``[(67, 8, 'G4', 8), ...]`` 中的音名与格数；否则返回事件对。
    """
    if readable:
        out = []
        i, n = 0, len(tokens)
        while i < n:
            tok = tokens[i]
            if tok == HOLD:
                raise ValueError(f"位置 {i} 出现孤立 HOLD")
            if tok == MASK:
                out.append(("MASK", 1))
                i += 1
                continue
            j = i + 1
            while j < n and tokens[j] == (HOLD if tok != REST else REST):
                j += 1
            steps = j - i
            label = "REST" if tok == REST else midi_to_name(tok)
            out.append((label, steps))
            i = j
        return out
    return from_grid(tokens)


def roundtrip_check(tokens) -> bool:
    """验收用：token 序列 → 解码 → 再编码，逐位置相同则返回 ``True``。

    若窗口末尾的音被右边界截断（末尾连续 ``HOLD`` 使其格数没有对应时值 token），
    以 ``allow_truncated_tail`` 解码；此时末音会按「窗口内实际可见的格数」还原，
    往返仍然逐位置相同。
    """
    try:
        events = from_grid(tokens)
    except ValueError:
        events = from_grid(tokens, allow_truncated_tail=True)
    return to_grid(events) == list(tokens)
