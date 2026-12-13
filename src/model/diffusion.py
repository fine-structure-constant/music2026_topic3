# -*- coding: utf-8 -*-
"""离散吸收式掩码扩散（Discrete Absorbing Masked Diffusion）。

数学形式（对齐 docs/research-plan.md §2 与 Austin et al., NeurIPS 2021 D3PM）：
- 设总步数为 ``T``（首版默认 32），``a_t`` 表示一个位置到第 ``t`` 步仍保持可见的概率，
  满足 ``a_0 = 1``、``a_T = 0`` 且单调递减；线性日程取 ``a_t = 1 - t / T``。
- 前向单步转移 ``q(x_t | x_{t-1})``：已为 ``MASK(130)`` 的位置保持 ``MASK``，
  仍可见的位置以概率 ``1 - a_t / a_{t-1}`` 转为 ``MASK``。
- 前向闭式边际 ``q(x_t | x_0)``：各位置独立以概率 ``a_t`` 保持原值，以 ``1 - a_t`` 变为 ``MASK``。
- 反向采样 ``p_theta(x_{t-1} | x_t)``：
  1. 已可见位置严格保持不变；
  2. 对仍为 ``MASK`` 的位置，以概率 ``(a_{t-1} - a_t) / (1 - a_t)`` 解开掩码
     （在 ``t = 1`` 时该概率恒为 1，数学上保证最终输出无 ``MASK`` 残留）；
  3. 被解开的位置从去噪网络给出的干净 token 分布 ``p_theta(x_0 | x_t, t, c)``（范围 ``0..129``）采样。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.constants import CLEAN_VOCAB_SIZE, MASK, NULL_COND_ID


@dataclass(frozen=True)
class NoiseSchedule:
    """吸收态掩码扩散的噪声日程。"""

    num_steps: int = 32
    kind: str = "linear"  # "linear" | "cosine"

    def __post_init__(self) -> None:
        if self.num_steps < 1:
            raise ValueError(f"num_steps 须 >= 1，实得 {self.num_steps}")
        if self.kind not in ("linear", "cosine"):
            raise ValueError(f"未知噪声日程：{self.kind!r}，支持 'linear' / 'cosine'")

    def alphas(self) -> list[float]:
        """返回长度 ``T + 1`` 的存活率表 ``[a_0, a_1, ..., a_T]``。"""
        T = self.num_steps
        if self.kind == "linear":
            vals = [1.0 - t / T for t in range(T + 1)]
        else:
            # 余弦日程并归一化，确保 a_0 == 1.0 且 a_T == 0.0
            s = 0.008
            raw = [
                math.cos(((t / T) + s) / (1.0 + s) * (math.pi / 2.0)) ** 2
                for t in range(T + 1)
            ]
            hi, lo = raw[0], raw[-1]
            vals = [(v - lo) / (hi - lo) for v in raw]
        vals[0] = 1.0
        vals[-1] = 0.0
        return vals

    def alpha(self, t: int) -> float:
        if not (0 <= t <= self.num_steps):
            raise ValueError(f"时间步 t={t} 越界，应在 0..{self.num_steps}")
        return self.alphas()[t]

    def alpha_tensor(self, t: torch.Tensor) -> torch.Tensor:
        table = torch.tensor(self.alphas(), dtype=torch.float32, device=t.device)
        return table[t]

    def target_mask_rate(self, t: int) -> float:
        return 1.0 - self.alpha(t)

    def forward_step_mask_prob(self, t: int) -> float:
        """从 ``t-1`` 到 ``t`` 时，仍可见位置被掩盖的概率 ``1 - a_t / a_{t-1}``。"""
        if not (1 <= t <= self.num_steps):
            raise ValueError(f"前向单步 t={t} 应在 1..{self.num_steps}")
        table = self.alphas()
        a_prev = table[t - 1]
        a_curr = table[t]
        if a_prev <= 0.0:
            return 1.0
        return max(0.0, min(1.0, 1.0 - a_curr / a_prev))

    def reverse_unmask_prob(self, t: int) -> float:
        """从 ``t`` 到 ``t-1`` 时，当前 ``MASK`` 位置被解开的概率 ``(a_{t-1} - a_t) / (1 - a_t)``。"""
        if not (1 <= t <= self.num_steps):
            raise ValueError(f"反向单步 t={t} 应在 1..{self.num_steps}")
        if t == 1:
            return 1.0
        table = self.alphas()
        a_prev = table[t - 1]
        a_curr = table[t]
        denom = 1.0 - a_curr
        if denom <= 0.0:
            return 1.0
        return max(0.0, min(1.0, (a_prev - a_curr) / denom))

    def step_for_mask_rate(self, target_rate: float) -> int:
        """找最接近给定目标掩码率（如 0.25 / 0.50 / 0.75）的整数时间步 ``t``。"""
        if not (0.0 <= target_rate <= 1.0):
            raise ValueError(f"target_rate 应在 [0, 1]，实得 {target_rate}")
        table = self.alphas()
        best_t = min(range(self.num_steps + 1), key=lambda t: abs((1.0 - table[t]) - target_rate))
        return best_t


def forward_step(
    x_prev: torch.Tensor,
    t: int,
    schedule: NoiseSchedule,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """单步前向加噪 ``q(x_t | x_{t-1})``，保持吸收性（已 MASK 的位置恒为 MASK）。"""
    p_mask = schedule.forward_step_mask_prob(t)
    if p_mask <= 0.0:
        return x_prev.clone()
    if p_mask >= 1.0:
        return torch.full_like(x_prev, MASK)
    u = torch.rand(x_prev.shape, device=x_prev.device, generator=generator)
    to_mask = (x_prev != MASK) & (u < p_mask)
    return torch.where(to_mask, torch.full_like(x_prev, MASK), x_prev)


def forward_sample(
    x0: torch.Tensor,
    t: int | torch.Tensor,
    schedule: NoiseSchedule,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """闭式前向加噪 ``q(x_t | x_0)``。

    - ``t = 0``：严格返回原序列克隆（0 掩码）；
    - ``t = T``：严格返回全 ``MASK`` 序列；
    - 支持标量 ``int`` 或形状 ``(B,)`` 的批时间步张量。
    """
    if isinstance(t, int):
        if t == 0:
            return x0.clone()
        if t == schedule.num_steps:
            return torch.full_like(x0, MASK)
        mask_prob = 1.0 - schedule.alpha(t)
        u = torch.rand(x0.shape, device=x0.device, generator=generator)
        return torch.where(u < mask_prob, torch.full_like(x0, MASK), x0)

    if t.ndim != 1 or t.shape[0] != x0.shape[0]:
        raise ValueError(f"批量时间步 t 形状应为 ({x0.shape[0]},)，实得 {tuple(t.shape)}")
    alpha_t = schedule.alpha_tensor(t).unsqueeze(-1)  # (B, 1)
    mask_prob = 1.0 - alpha_t
    u = torch.rand(x0.shape, device=x0.device, generator=generator)
    is_masked = u < mask_prob
    # 边界精确处理
    is_masked = torch.where((t == 0).unsqueeze(-1), torch.zeros_like(is_masked), is_masked)
    is_masked = torch.where((t == schedule.num_steps).unsqueeze(-1), torch.ones_like(is_masked), is_masked)
    return torch.where(is_masked, torch.full_like(x0, MASK), x0)


def masked_cross_entropy_loss(
    logits: torch.Tensor,
    x0: torch.Tensor,
    x_t: torch.Tensor,
    label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, float, int]:
    """仅在被掩码位置（``x_t == MASK``）计算预测干净 token（``0..129``）的交叉熵。

    返回 ``(loss_tensor, masked_accuracy, num_masked_positions)``。
    """
    mask = x_t == MASK
    num_masked = int(mask.sum().item())
    if num_masked == 0:
        zero = logits.sum() * 0.0
        return zero, 0.0, 0

    masked_logits = logits[mask]  # (N_mask, 130)
    masked_targets = x0[mask]     # (N_mask,)
    loss = F.cross_entropy(masked_logits, masked_targets, label_smoothing=label_smoothing)
    with torch.no_grad():
        preds = masked_logits.argmax(dim=-1)
        acc = float((preds == masked_targets).float().mean().item())
    return loss, acc, num_masked


def _apply_top_p(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    if top_p >= 1.0:
        return probs
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    # 保留累积概率刚超过 top_p 的那个 token，保证每位置至少保留 1 个候选
    remove_mask = (cum_probs - sorted_probs) > top_p
    sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(probs)
    out.scatter_(dim=-1, index=sorted_indices, src=sorted_probs)
    return out


def _sample_categorical_deterministic(
    probs: torch.Tensor,
    generator: torch.Generator | None = None,
    u_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """使用逆变换采样从 ``probs (..., V)`` 中确定性抽样，跨 CPU/CUDA 行为稳定。"""
    cdf = torch.cumsum(probs, dim=-1)
    cdf[..., -1] = 1.0
    if u_override is not None:
        u = u_override.unsqueeze(-1)
    else:
        u = torch.rand(probs.shape[:-1] + (1,), device=probs.device, generator=generator)
    # 找到第一个 cdf >= u 的下标
    idx = (cdf >= u).to(torch.int64).argmax(dim=-1)
    return idx.clamp(0, CLEAN_VOCAB_SIZE - 1)


@torch.no_grad()
def reverse_sample(
    model: nn.Module,
    x_start: torch.Tensor,
    t_start: int,
    schedule: NoiseSchedule,
    region_id: torch.Tensor | None = None,
    meter_id: torch.Tensor | None = None,
    cfg_scale: float = 1.0,
    temperature: float = 1.0,
    top_p: float = 1.0,
    generator: torch.Generator | None = None,
    sample_seeds: list[int] | None = None,
    return_trajectory: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, list[tuple[int, torch.Tensor]]]:
    """从给定初始状态 ``x_start``（时间步 ``t_start``）逐步反向去噪至 ``t = 0``。

    若传入长度等于 ``B`` 的 ``sample_seeds``，则逐样本在 CPU 上按各自独立种子预生成每步随机数，
    既享受大批量 GPU 加速，又保证单样本按其 ``sample_seed`` 独立复跑与批量结果完全一致。

    硬不变量（代码内显式校验）：
    1. 初始非 ``MASK`` 的可见位置全程不被修改；
    2. 最终输出中不含任何 ``MASK (130)``，所有值均在 ``0..129``。
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature 须 > 0，实得 {temperature}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p 须在 (0, 1]，实得 {top_p}")
    if not (0 <= t_start <= schedule.num_steps):
        raise ValueError(f"t_start={t_start} 越界，应在 0..{schedule.num_steps}")

    model.eval()
    device = x_start.device
    x = x_start.clone()
    orig_visible = x_start != MASK
    batch_size, seq_len = x.shape

    trajectory: list[tuple[int, torch.Tensor]] = []
    if return_trajectory:
        trajectory.append((t_start, x.detach().cpu().clone()))

    if t_start == 0:
        if (x == MASK).any():
            raise ValueError("t_start=0 时输入不应包含 MASK")
        return (x, trajectory) if return_trajectory else x

    u_cat_all = None
    u_unmask_all = None
    if sample_seeds is not None:
        if len(sample_seeds) != batch_size:
            raise ValueError(f"sample_seeds 长度 {len(sample_seeds)} 与 batch_size={batch_size} 不符")
        cat_rows = []
        unmask_rows = []
        for s in sample_seeds:
            g_cpu = torch.Generator(device="cpu").manual_seed(int(s))
            cat_rows.append(torch.rand((t_start, seq_len), generator=g_cpu))
            unmask_rows.append(torch.rand((t_start, seq_len), generator=g_cpu))
        u_cat_all = torch.stack(cat_rows, dim=0).to(device)        # (B, t_start, L)
        u_unmask_all = torch.stack(unmask_rows, dim=0).to(device)  # (B, t_start, L)

    use_cfg = (
        cfg_scale != 1.0
        and getattr(model, "is_conditional", False)
        and (region_id is not None or meter_id is not None)
    )
    null_region = torch.full((batch_size,), NULL_COND_ID, dtype=torch.long, device=device) if region_id is not None else None
    null_meter = torch.full((batch_size,), NULL_COND_ID, dtype=torch.long, device=device) if meter_id is not None else None

    for step_idx, t in enumerate(range(t_start, 0, -1)):
        currently_masked = x == MASK
        if not currently_masked.any():
            if return_trajectory:
                trajectory.append((t - 1, x.detach().cpu().clone()))
            continue

        t_batch = torch.full((batch_size,), t, dtype=torch.long, device=device)
        if use_cfg:
            cond_logits = model(x, t_batch, region_id=region_id, meter_id=meter_id)
            uncond_logits = model(x, t_batch, region_id=null_region, meter_id=null_meter)
            logits = uncond_logits + cfg_scale * (cond_logits - uncond_logits)
        else:
            logits = model(x, t_batch, region_id=region_id, meter_id=meter_id)

        scaled_logits = logits.float() / temperature
        probs = F.softmax(scaled_logits, dim=-1)
        if top_p < 1.0:
            probs = _apply_top_p(probs, top_p)

        u_cat = u_cat_all[:, step_idx, :] if u_cat_all is not None else None
        x0_pred = _sample_categorical_deterministic(probs, generator=generator, u_override=u_cat)

        if t == 1:
            unmask = currently_masked
        else:
            p_unmask = schedule.reverse_unmask_prob(t)
            if u_unmask_all is not None:
                u = u_unmask_all[:, step_idx, :]
            else:
                u = torch.rand(x.shape, device=device, generator=generator)
            unmask = currently_masked & (u < p_unmask)

        x = torch.where(unmask, x0_pred, x)
        if return_trajectory:
            trajectory.append((t - 1, x.detach().cpu().clone()))

    # 终态不变量硬检查
    if (x == MASK).any():
        raise RuntimeError("反向采样结束后仍存在 MASK，违反零掩码不变量")
    if orig_visible.any() and not torch.equal(x[orig_visible], x_start[orig_visible]):
        raise RuntimeError("反向采样修改了初始可见位置，违反可见位保持不变量")

    return (x, trajectory) if return_trajectory else x
