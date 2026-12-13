# -*- coding: utf-8 -*-
"""独立频次补全基线（Positional Frequency Baseline）。

对齐 docs/research-plan.md §3：
「首版基线从训练集中估计各网格位置的干净 token 频率，独立填补掩码，与模型使用相同的解码规则。」
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch

from src.model.constants import CLEAN_VOCAB_SIZE, MASK, SEQ_LEN
from src.model.diffusion import _sample_categorical_deterministic


class PositionalFrequencyBaseline:
    """按 32 个网格位置统计训练集干净 token 频率，并在掩码位独立采样补全。"""

    def __init__(
        self,
        counts: torch.Tensor,
        smoothing: float = 0.0,
        num_train_samples: int = 0,
    ) -> None:
        if counts.shape != (SEQ_LEN, CLEAN_VOCAB_SIZE):
            raise ValueError(
                f"counts 形状应为 ({SEQ_LEN}, {CLEAN_VOCAB_SIZE})，实得 {tuple(counts.shape)}"
            )
        self.counts = counts.to(dtype=torch.float64)
        self.smoothing = float(smoothing)
        self.num_train_samples = int(num_train_samples)

        adjusted = self.counts + self.smoothing
        row_sums = adjusted.sum(dim=-1, keepdim=True)
        if (row_sums <= 0).any():
            raise ValueError("存在无样本计数的网格位置，无法归一化分布")
        self.probs = (adjusted / row_sums).to(dtype=torch.float32)

    @classmethod
    def fit(
        cls,
        token_sequences: Iterable[list[int]],
        smoothing: float = 0.0,
    ) -> "PositionalFrequencyBaseline":
        counts = torch.zeros((SEQ_LEN, CLEAN_VOCAB_SIZE), dtype=torch.float64)
        n = 0
        for seq in token_sequences:
            if len(seq) != SEQ_LEN:
                raise ValueError(f"训练序列长度应为 {SEQ_LEN}，实得 {len(seq)}")
            for pos, tok in enumerate(seq):
                if not (0 <= tok < CLEAN_VOCAB_SIZE):
                    raise ValueError(f"基线拟合遇到非法 token={tok}（pos={pos}）")
                counts[pos, tok] += 1.0
            n += 1
        if n == 0:
            raise ValueError("基线拟合收到空训练集")
        return cls(counts=counts, smoothing=smoothing, num_train_samples=n)

    def reconstruct(
        self,
        noised_tokens: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """与扩散模型共享 ``noised_tokens``，保留可见位，对 ``MASK`` 位独立按位置频次抽样。"""
        is_1d = noised_tokens.ndim == 1
        x = noised_tokens.unsqueeze(0) if is_1d else noised_tokens
        B, L = x.shape
        if L != SEQ_LEN:
            raise ValueError(f"输入长度应为 {SEQ_LEN}，实得 {L}")

        probs = self.probs.to(device=x.device).unsqueeze(0).expand(B, L, CLEAN_VOCAB_SIZE)
        sampled = _sample_categorical_deterministic(probs, generator=generator)
        out = torch.where(x == MASK, sampled, x)

        # 不变量校验
        if (out == MASK).any():
            raise RuntimeError("基线补全输出含 MASK")
        orig_visible = x != MASK
        if orig_visible.any() and not torch.equal(out[orig_visible], x[orig_visible]):
            raise RuntimeError("基线补全改动了可见位置")

        return out.squeeze(0) if is_1d else out

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "seq_len": SEQ_LEN,
            "clean_vocab_size": CLEAN_VOCAB_SIZE,
            "smoothing": self.smoothing,
            "num_train_samples": self.num_train_samples,
            "counts": self.counts.to(dtype=torch.int64).tolist(),
        }
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PositionalFrequencyBaseline":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        counts = torch.tensor(payload["counts"], dtype=torch.float64)
        return cls(
            counts=counts,
            smoothing=float(payload.get("smoothing", 0.0)),
            num_train_samples=int(payload.get("num_train_samples", 0)),
        )
