# -*- coding: utf-8 -*-
"""去噪网络架构：残差膨胀 1D CNN 与 DiT 风格双向 Transformer。

两种架构共享完全一致的前向接口：
``logits = model(x_t, t, region_id=None, meter_id=None)``
- 输入 ``x_t``: ``(B, 32)``，取值 ``0..130``（含 ``MASK=130``）
- 输入 ``t``: ``(B,)``，整型时间步 ``0..T``
- 可选条件 ``region_id``（0=NULL, 1..11=省市）与 ``meter_id``（0=NULL, 1=2/4, 2=4/4）
- 输出 ``logits``: ``(B, 32, 130)``，预测干净词表 ``0..129``
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.constants import (
    CLEAN_VOCAB_SIZE,
    INPUT_VOCAB_SIZE,
    NUM_METER_CLASSES,
    NUM_REGION_CLASSES,
    SEQ_LEN,
)


class SinusoidalTimeEmbedding(nn.Module):
    """标准正弦时间步编码 + 两层 SiLU MLP。"""

    def __init__(self, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.embed_dim // 2
        device = t.device
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.embed_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class ConditionEmbedder(nn.Module):
    """时间步与可选条件（地域 region / 拍号 meter）的联合嵌入器。"""

    def __init__(
        self,
        d_model: int,
        use_region: bool = False,
        use_meter: bool = False,
    ) -> None:
        super().__init__()
        self.use_region = use_region
        self.use_meter = use_meter
        self.time_embed = SinusoidalTimeEmbedding(min(128, d_model), d_model)
        self.region_embed = nn.Embedding(NUM_REGION_CLASSES, d_model) if use_region else None
        self.meter_embed = nn.Embedding(NUM_METER_CLASSES, d_model) if use_meter else None

        if self.region_embed is not None:
            nn.init.normal_(self.region_embed.weight, std=0.02)
        if self.meter_embed is not None:
            nn.init.normal_(self.meter_embed.weight, std=0.02)

    @property
    def is_conditional(self) -> bool:
        return self.use_region or self.use_meter

    def forward(
        self,
        t: torch.Tensor,
        region_id: torch.Tensor | None = None,
        meter_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        cond = self.time_embed(t)
        if self.region_embed is not None:
            if region_id is None:
                region_id = torch.zeros_like(t)
            cond = cond + self.region_embed(region_id)
        if self.meter_embed is not None:
            if meter_id is None:
                meter_id = torch.zeros_like(t)
            cond = cond + self.meter_embed(meter_id)
        return cond


# --------------------------------------------------------------------------
# 架构一：残差膨胀 1D 卷积网络（对齐 docs/research-plan.md 首版基线架构）
# --------------------------------------------------------------------------

class ResConv1DBlock(nn.Module):
    """带 FiLM 条件调制的残差膨胀 1D 卷积块。"""

    def __init__(
        self,
        d_model: int,
        dilation: int = 1,
        dropout: float = 0.1,
        groups: int = 8,
    ) -> None:
        super().__init__()
        g = groups if d_model % groups == 0 else 1
        self.norm1 = nn.GroupNorm(g, d_model)
        self.film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, d_model * 2),
        )
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(g, d_model)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L), cond: (B, C)
        scale, shift = self.film(cond).chunk(2, dim=-1)
        h = self.norm1(x)
        h = h * (1.0 + scale.unsqueeze(-1)) + shift.unsqueeze(-1)
        h = self.conv1(F.silu(h))
        h = self.norm2(h)
        h = self.conv2(self.dropout(F.silu(h)))
        return x + h


class Conv1DDenoiser(nn.Module):
    """时间步/条件调制的残差膨胀 1D CNN 去噪网络。"""

    def __init__(
        self,
        d_model: int = 192,
        num_layers: int = 8,
        dropout: float = 0.1,
        use_region: bool = False,
        use_meter: bool = False,
        seq_len: int = SEQ_LEN,
        dilations: list[int] | None = None,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.token_embed = nn.Embedding(INPUT_VOCAB_SIZE, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.cond_embed = ConditionEmbedder(d_model, use_region=use_region, use_meter=use_meter)

        if dilations is None:
            cycle = [1, 2, 4, 8]
            dilations = [cycle[i % len(cycle)] for i in range(num_layers)]
        self.blocks = nn.ModuleList([
            ResConv1DBlock(d_model, dilation=d, dropout=dropout) for d in dilations
        ])
        g = 8 if d_model % 8 == 0 else 1
        self.final_norm = nn.GroupNorm(g, d_model)
        self.head = nn.Linear(d_model, CLEAN_VOCAB_SIZE)

    @property
    def is_conditional(self) -> bool:
        return self.cond_embed.is_conditional

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        region_id: torch.Tensor | None = None,
        meter_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.token_embed(x_t) + self.pos_embed[:, : x_t.shape[1], :]
        cond = self.cond_embed(t, region_id=region_id, meter_id=meter_id)
        h = h.transpose(1, 2)  # (B, C, L)
        for blk in self.blocks:
            h = blk(h, cond)
        h = F.silu(self.final_norm(h)).transpose(1, 2)  # (B, L, C)
        return self.head(h)


# --------------------------------------------------------------------------
# 架构二：DiT 风格 AdaLN-Zero 双向 Transformer（主力架构）
# --------------------------------------------------------------------------

def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class DiTBlock(nn.Module):
    """双向多头自注意力 + AdaLN-Zero 条件调制块。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} 须被 n_heads={n_heads} 整除")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.proj_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, d_model),
            nn.Dropout(dropout),
        )

        # AdaLN-Zero：6 组调制参数初始化为 0，训练初期近似恒等映射
        self.adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 6 * d_model),
        )
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def _attention(self, x: torch.Tensor) -> torch.Tensor:
        B, L, C = x.shape
        qkv = self.qkv(x).reshape(B, L, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        attn_out = attn_out.transpose(1, 2).reshape(B, L, C)
        return self.proj_drop(self.proj(attn_out))

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN(cond).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self._attention(_modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class TransformerDenoiser(nn.Module):
    """DiT 风格 AdaLN-Zero 双向 Transformer 去噪网络。"""

    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 6,
        n_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        use_region: bool = False,
        use_meter: bool = False,
        seq_len: int = SEQ_LEN,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.token_embed = nn.Embedding(INPUT_VOCAB_SIZE, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.emb_drop = nn.Dropout(dropout)
        self.cond_embed = ConditionEmbedder(d_model, use_region=use_region, use_meter=use_meter)

        self.blocks = nn.ModuleList([
            DiTBlock(d_model=d_model, n_heads=n_heads, mlp_ratio=mlp_ratio, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaLN = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 2 * d_model),
        )
        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        self.head = nn.Linear(d_model, CLEAN_VOCAB_SIZE)

        nn.init.normal_(self.token_embed.weight, std=0.02)

    @property
    def is_conditional(self) -> bool:
        return self.cond_embed.is_conditional

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        region_id: torch.Tensor | None = None,
        meter_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.emb_drop(self.token_embed(x_t) + self.pos_embed[:, : x_t.shape[1], :])
        cond = self.cond_embed(t, region_id=region_id, meter_id=meter_id)
        for blk in self.blocks:
            h = blk(h, cond)
        shift, scale = self.final_adaLN(cond).chunk(2, dim=-1)
        h = _modulate(self.final_norm(h), shift, scale)
        return self.head(h)


def build_denoiser(model_cfg: dict[str, Any]) -> nn.Module:
    """根据配置字典构建去噪网络。"""
    arch = model_cfg.get("arch", "transformer")
    if arch == "conv1d":
        return Conv1DDenoiser(
            d_model=int(model_cfg.get("d_model", 192)),
            num_layers=int(model_cfg.get("num_layers", 8)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            use_region=bool(model_cfg.get("use_region", False)),
            use_meter=bool(model_cfg.get("use_meter", False)),
            seq_len=int(model_cfg.get("seq_len", SEQ_LEN)),
            dilations=model_cfg.get("dilations"),
        )
    if arch == "transformer":
        return TransformerDenoiser(
            d_model=int(model_cfg.get("d_model", 256)),
            num_layers=int(model_cfg.get("num_layers", 6)),
            n_heads=int(model_cfg.get("n_heads", 4)),
            mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
            dropout=float(model_cfg.get("dropout", 0.1)),
            use_region=bool(model_cfg.get("use_region", False)),
            use_meter=bool(model_cfg.get("use_meter", False)),
            seq_len=int(model_cfg.get("seq_len", SEQ_LEN)),
        )
    raise ValueError(f"不支持的网络架构：{arch!r}，可选 'conv1d' 或 'transformer'")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
