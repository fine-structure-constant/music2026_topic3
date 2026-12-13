# -*- coding: utf-8 -*-
"""扩展演示：基于 32 格离散扩散模型的滑窗长曲续写（Outpainting）。

原理：
  1. 首窗（32 格）：从全 MASK 反向生成初始 32 格旋律；
  2. 后续每个窗口：锁定上一窗后半段（默认 16 格）为可见上下文，
     将新扩展的 16 格设为 MASK，调用同一个 32 格扩散模型从 t=T 反向补全；
  3. 逐窗拼接即可生成 64 / 96 / 128 格等任意长单声部旋律（同时保持 32 格核心接口不变）。
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any

import torch

from src.model.constants import MASK, NULL_COND_ID, SEQ_LEN, meter_to_id, region_to_id
from src.model.diffusion import NoiseSchedule, reverse_sample
from src.model.io_utils import build_run_manifest, sha256_file, write_json, write_jsonl
from src.model.metrics import count_orphan_holds, extract_contour_features, is_valid_segment
from src.model.networks import build_denoiser

REPO_ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def generate_long_melody(
    model: torch.nn.Module,
    schedule: NoiseSchedule,
    total_steps: int,
    overlap: int,
    seed: int,
    device: torch.device,
    region: str | None = None,
    meter: str | None = "2/4",
    cfg_scale: float = 1.5,
    temperature: float = 1.0,
    top_p: float = 0.95,
    prefix_tokens: list[int] | None = None,
) -> list[int]:
    stride = SEQ_LEN - overlap
    if stride <= 0 or overlap <= 0 or overlap >= SEQ_LEN:
        raise ValueError(f"overlap={overlap} 必须在 1..{SEQ_LEN - 1} 之间")
    if total_steps < SEQ_LEN or (total_steps - SEQ_LEN) % stride != 0:
        raise ValueError(f"total_steps={total_steps} 须满足 total_steps = 32 + k * {stride}")

    is_cond = getattr(model, "is_conditional", False)
    r_id = torch.tensor([region_to_id(region)], dtype=torch.long, device=device) if is_cond else None
    m_id = torch.tensor([meter_to_id(meter)], dtype=torch.long, device=device) if is_cond else None
    eff_cfg = cfg_scale if (is_cond and (region is not None or meter is not None)) else 1.0

    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    # 窗口 0：若提供前导旋律则以其为起点，否则从全 MASK 生成
    if prefix_tokens is not None:
        if len(prefix_tokens) != SEQ_LEN:
            raise ValueError(f"prefix_tokens 长度须为 {SEQ_LEN}")
        melody = list(prefix_tokens)
    else:
        x_init = torch.full((1, SEQ_LEN), MASK, dtype=torch.long, device=device)
        first = reverse_sample(
            model=model,
            x_start=x_init,
            t_start=schedule.num_steps,
            schedule=schedule,
            region_id=r_id,
            meter_id=m_id,
            cfg_scale=eff_cfg,
            temperature=temperature,
            top_p=top_p,
            generator=gen,
        )
        melody = first[0].detach().cpu().tolist()

    # 逐窗滑窗续写
    while len(melody) < total_steps:
        ctx = melody[-overlap:]
        window_in = torch.tensor([ctx + [MASK] * stride], dtype=torch.long, device=device)
        out = reverse_sample(
            model=model,
            x_start=window_in,
            t_start=schedule.num_steps,
            schedule=schedule,
            region_id=r_id,
            meter_id=m_id,
            cfg_scale=eff_cfg,
            temperature=temperature,
            top_p=top_p,
            generator=gen,
        )
        new_chunk = out[0].detach().cpu().tolist()[overlap:]
        melody.extend(new_chunk)

    return melody


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于 32 格扩散模型的滑窗长曲续写演示")
    parser.add_argument("--checkpoint", required=True, help="模型 checkpoint 路径")
    parser.add_argument("--run-id", required=True, help="运行 ID")
    parser.add_argument("--total-steps", type=int, default=96, help="目标总格数（如 96=24拍=12小节2/4）")
    parser.add_argument("--overlap", type=int, default=16, help="重叠上下文格数")
    parser.add_argument("--regions", default="unconditional,shaanxi,guangdong,sichuan,henan", help="逗号分隔的生成地域列表")
    parser.add_argument("--meter", default="2/4", help="拍号条件")
    parser.add_argument("--cfg-scale", type=float, default=1.5, help="CFG 引导强度")
    parser.add_argument("--temperature", type=float, default=0.95, help="采样温度")
    parser.add_argument("--top-p", type=float, default=0.95, help="核采样 top-p")
    parser.add_argument("--seed", type=int, default=20261206, help="基础随机种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = Path(args.checkpoint)
    if not ckpt_p.is_absolute():
        ckpt_p = REPO_ROOT / ckpt_p
    ckpt_sha = sha256_file(ckpt_p)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)

    model = build_denoiser(ckpt["model_cfg"]).to(device)
    model.load_state_dict(ckpt.get("ema_state_dict") or ckpt["model_state_dict"])
    model.eval()
    schedule = NoiseSchedule(
        num_steps=int(ckpt["diffusion_cfg"].get("num_steps", 32)),
        kind=str(ckpt["diffusion_cfg"].get("schedule", "linear")),
    )

    raw_regions = [x.strip() for x in args.regions.split(",") if x.strip()]
    demos: list[dict[str, Any]] = []
    for i, r_name in enumerate(raw_regions):
        reg = None if r_name in ("unconditional", "null", "none") else r_name
        s_seed = args.seed + i * 17
        tokens = generate_long_melody(
            model=model,
            schedule=schedule,
            total_steps=args.total_steps,
            overlap=args.overlap,
            seed=s_seed,
            device=device,
            region=reg,
            meter=args.meter if reg is not None else None,
            cfg_scale=args.cfg_scale,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        demos.append({
            "run_id": args.run_id,
            "demo_id": f"long-{i + 1:02d}-{r_name}",
            "cond_region": reg,
            "cond_meter": args.meter if reg is not None else None,
            "cfg_scale": args.cfg_scale if reg is not None else 1.0,
            "total_steps": args.total_steps,
            "overlap_steps": args.overlap,
            "sample_seed": s_seed,
            "valid": is_valid_segment(tokens),
            "orphan_hold_count": count_orphan_holds(tokens),
            "contour": extract_contour_features(tokens),
            "tokens": tokens,
        })

    for base_dir in (REPO_ROOT / "runs" / args.run_id, REPO_ROOT / "results" / args.run_id):
        base_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(base_dir / "long_melodies.jsonl", demos)

    cmd = "python -m src.model.extend_long " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    manifest = build_run_manifest(
        run_id=args.run_id,
        stage="extend_long_demo",
        repo_root=REPO_ROOT,
        data_meta={"data_kind": "real", "dataset_version": "v261103"},
        config=vars(args),
        command=cmd,
        seeds={"base_seed": args.seed},
        status="completed",
        outputs={"archived_file": f"results/{args.run_id}/long_melodies.jsonl"},
        checkpoint={
            "path": str(args.checkpoint),
            "sha256": ckpt_sha,
            "train_run_id": ckpt.get("run_id"),
            "epoch": ckpt.get("epoch"),
        },
        summary_metrics={
            "num_demos": len(demos),
            "all_valid": all(d["valid"] for d in demos),
            "total_orphan_holds": sum(d["orphan_hold_count"] for d in demos),
        },
        notes=["此为 32 格模型的滑窗长曲续写附加演示，独立存放，不影响 32 格主实验接口。"],
    )
    write_json(REPO_ROOT / "runs" / args.run_id / "run.json", manifest)
    write_json(REPO_ROOT / "results" / args.run_id / "run.json", manifest)
    print(f"[{args.run_id}] Generated {len(demos)} long melodies ({args.total_steps} steps each).", flush=True)


if __name__ == "__main__":
    main()
