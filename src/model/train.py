# -*- coding: utf-8 -*-
"""离散掩码扩散模型训练与 SFT 微调入口。

用法示例：
  python -m src.model.train --config configs/fixture_smoke.json --run-id fixture-smoke
  python -m src.model.train --config configs/m2_transformer_13vol.json --run-id m2-transformer-13vol
  python -m src.model.train --config configs/m3_sft_shaanxi1.json --run-id m3-sft-shaanxi1 \
      --init-from runs/m2-transformer-13vol/best.pt
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.model.constants import NULL_COND_ID, REGIONS, REGION_TO_ID
from src.model.dataset import MelodyDataset, filter_records_by_split, load_records
from src.model.diffusion import NoiseSchedule, forward_sample, masked_cross_entropy_loss
from src.model.io_utils import build_run_manifest, read_json, sha256_file, write_json, write_jsonl
from src.model.networks import build_denoiser, count_parameters

REPO_ROOT = Path(__file__).resolve().parents[2]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    schedule: NoiseSchedule,
    device: torch.device,
    eval_seed: int,
    use_amp: bool,
    eval_mask_rates: tuple[float, ...] = (0.25, 0.50, 0.75, 1.0),
) -> dict[str, Any]:
    """在固定种子下做可复现验证：包含随机均匀时间步损失以及各档掩码率（0.25/0.50/0.75/1.0）损失。"""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(eval_seed)

    total_loss = 0.0
    total_correct = 0.0
    total_masked = 0

    rate_stats: dict[str, dict[str, float]] = {
        f"{r:.2f}": {"loss_sum": 0.0, "correct": 0.0, "masked": 0.0}
        for r in eval_mask_rates
    }

    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    for batch in loader:
        x0 = batch["tokens"].to(device)
        region_id = batch["region_id"].to(device)
        meter_id = batch["meter_id"].to(device)
        B = x0.shape[0]

        # 1. 全局均匀时间步 t in [1, T]
        t = torch.randint(1, schedule.num_steps + 1, (B,), device=device, generator=gen)
        x_t = forward_sample(x0, t, schedule, generator=gen)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
            logits = model(x_t, t, region_id=region_id, meter_id=meter_id)
            loss, acc, n_m = masked_cross_entropy_loss(logits.float(), x0, x_t)
        if n_m > 0:
            total_loss += float(loss.item()) * n_m
            total_correct += acc * n_m
            total_masked += n_m

        # 2. 分档目标掩码率诊断
        for r in eval_mask_rates:
            t_r = schedule.step_for_mask_rate(r)
            t_vec = torch.full((B,), t_r, dtype=torch.long, device=device)
            x_tr = forward_sample(x0, t_r, schedule, generator=gen)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                logits_r = model(x_tr, t_vec, region_id=region_id, meter_id=meter_id)
                loss_r, acc_r, n_mr = masked_cross_entropy_loss(logits_r.float(), x0, x_tr)
            if n_mr > 0:
                slot = rate_stats[f"{r:.2f}"]
                slot["loss_sum"] += float(loss_r.item()) * n_mr
                slot["correct"] += acc_r * n_mr
                slot["masked"] += n_mr

    out: dict[str, Any] = {
        "loss": round(total_loss / total_masked, 5) if total_masked > 0 else float("nan"),
        "mask_acc": round(total_correct / total_masked, 5) if total_masked > 0 else 0.0,
        "masked_tokens": int(total_masked),
        "by_mask_rate": {},
    }
    for rk, slot in rate_stats.items():
        if slot["masked"] > 0:
            out["by_mask_rate"][rk] = {
                "loss": round(slot["loss_sum"] / slot["masked"], 5),
                "mask_acc": round(slot["correct"] / slot["masked"], 5),
            }
    return out


@torch.no_grad()
def compute_region_embedding_similarity(model: nn.Module) -> dict[str, Any] | None:
    """若模型启用了地域条件嵌入，计算 11 个省市嵌入之间的余弦相似度矩阵及最近邻。"""
    cond_embed = getattr(model, "cond_embed", None)
    if cond_embed is None or getattr(cond_embed, "region_embed", None) is None:
        return None
    w = cond_embed.region_embed.weight.detach().float().cpu()  # (12, D), 0=NULL
    ids = [REGION_TO_ID[r] for r in REGIONS]
    vecs = F.normalize(w[ids], p=2, dim=-1)  # (11, D)
    sim = (vecs @ vecs.T).tolist()
    matrix = {
        REGIONS[i]: {REGIONS[j]: round(float(sim[i][j]), 4) for j in range(len(REGIONS))}
        for i in range(len(REGIONS))
    }
    nearest: dict[str, list[dict[str, Any]]] = {}
    for i, reg in enumerate(REGIONS):
        others = [
            {"region": REGIONS[j], "cosine": round(float(sim[i][j]), 4)}
            for j in range(len(REGIONS))
            if j != i
        ]
        others.sort(key=lambda x: x["cosine"], reverse=True)
        nearest[reg] = others[:3]
    return {
        "regions": list(REGIONS),
        "cosine_matrix": matrix,
        "top3_nearest_neighbors": nearest,
    }


def _load_init_weights(model: nn.Module, init_ckpt_path: Path, device: torch.device) -> dict[str, Any]:
    ckpt = torch.load(init_ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    return {
        "path": str(init_ckpt_path),
        "sha256": sha256_file(init_ckpt_path),
        "parent_run_id": ckpt.get("run_id"),
        "parent_epoch": ckpt.get("epoch"),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }


def train_from_config(
    config: dict[str, Any],
    run_id: str,
    init_from: str | None = None,
    archive_results: bool = True,
    command_str: str = "",
) -> dict[str, Any]:
    seed = int(config.get("seed", 20261206))
    set_global_seed(seed)

    device_req = config.get("device", "auto")
    if device_req == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_req)

    data_cfg = config["data"]
    diff_cfg = config["diffusion"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    data_path = REPO_ROOT / data_cfg["path"] if not Path(data_cfg["path"]).is_absolute() else Path(data_cfg["path"])
    records, data_meta = load_records(data_path, volumes=data_cfg.get("volumes", "all"), repo_root=REPO_ROOT)

    train_split_name = data_cfg.get("train_split", "train")
    val_split_name = data_cfg.get("val_split", "val")
    train_records = filter_records_by_split(records, train_split_name)
    val_records = filter_records_by_split(records, val_split_name)
    if not val_records:
        # fixture 全部标为 train，联调时以同一批样本做过拟合验证
        val_records = train_records
        val_split_name = train_split_name

    train_ds = MelodyDataset(train_records)
    val_ds = MelodyDataset(val_records)

    batch_size = min(int(train_cfg.get("batch_size", 256)), len(train_ds))
    eval_batch_size = min(int(train_cfg.get("eval_batch_size", 512)), len(val_ds))
    dl_gen = torch.Generator()
    dl_gen.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False, generator=dl_gen)
    val_loader = DataLoader(val_ds, batch_size=eval_batch_size, shuffle=False, drop_last=False)

    schedule = NoiseSchedule(
        num_steps=int(diff_cfg.get("num_steps", 32)),
        kind=str(diff_cfg.get("schedule", "linear")),
    )
    model = build_denoiser(model_cfg).to(device)
    n_params = count_parameters(model)

    init_info = None
    if init_from is not None:
        init_path = Path(init_from)
        if not init_path.is_absolute():
            init_path = REPO_ROOT / init_path
        init_info = _load_init_weights(model, init_path, device)

    ema_decay = float(train_cfg.get("ema_decay", 0.0))
    ema_model = copy.deepcopy(model).to(device) if ema_decay > 0.0 else None
    if ema_model is not None:
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    epochs = int(train_cfg.get("epochs", 50))
    lr = float(train_cfg.get("lr", 3e-4))
    min_lr = float(train_cfg.get("min_lr", lr * 0.05))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    warmup_epochs = int(train_cfg.get("warmup_epochs", max(1, epochs // 15)))
    eval_every = int(train_cfg.get("eval_every", 1))
    cond_drop_prob = float(train_cfg.get("cond_drop_prob", 0.0))
    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_grad_scaler = use_amp and amp_dtype == torch.float16

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler(enabled=use_grad_scaler)

    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = min(total_steps - 1, warmup_epochs * len(train_loader)) if total_steps > 1 else 0

    def lr_for_step(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return lr * float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return min_lr + (lr - min_lr) * cosine

    run_dir = REPO_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    train_gen = torch.Generator(device=device)
    train_gen.manual_seed(seed + 101)

    best_val_loss = float("inf")
    best_epoch = 0
    best_val_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    global_step = 0
    t_start_all = time.perf_counter()

    print(
        f"[{run_id}] device={device} arch={model_cfg.get('arch')} params={n_params:,} "
        f"train={len(train_ds)} val={len(val_ds)} epochs={epochs} bs={batch_size} "
        f"cond=(region:{model_cfg.get('use_region', False)}, meter:{model_cfg.get('use_meter', False)})",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        acc_sum = 0.0
        masked_sum = 0

        for batch in train_loader:
            cur_lr = lr_for_step(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            x0 = batch["tokens"].to(device)
            region_id = batch["region_id"].to(device)
            meter_id = batch["meter_id"].to(device)
            B = x0.shape[0]

            if cond_drop_prob > 0.0 and getattr(model, "is_conditional", False):
                drop_mask = torch.rand((B,), device=device, generator=train_gen) < cond_drop_prob
                region_id = torch.where(drop_mask, torch.full_like(region_id, NULL_COND_ID), region_id)
                meter_id = torch.where(drop_mask, torch.full_like(meter_id, NULL_COND_ID), meter_id)

            t = torch.randint(1, schedule.num_steps + 1, (B,), device=device, generator=train_gen)
            x_t = forward_sample(x0, t, schedule, generator=train_gen)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(x_t, t, region_id=region_id, meter_id=meter_id)
                loss, acc, n_m = masked_cross_entropy_loss(
                    logits.float(), x0, x_t, label_smoothing=label_smoothing
                )

            if n_m > 0:
                if use_grad_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()

                if ema_model is not None:
                    update_ema(ema_model, model, ema_decay)

                loss_sum += float(loss.item()) * n_m
                acc_sum += acc * n_m
                masked_sum += n_m

            global_step += 1

        train_loss = round(loss_sum / masked_sum, 5) if masked_sum > 0 else float("nan")
        train_acc = round(acc_sum / masked_sum, 5) if masked_sum > 0 else 0.0

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": round(lr_for_step(max(0, global_step - 1)), 7),
            "train_loss": train_loss,
            "train_mask_acc": train_acc,
            "elapsed_sec": round(time.perf_counter() - ep_t0, 3),
        }

        if epoch % eval_every == 0 or epoch == epochs:
            eval_net = ema_model if ema_model is not None else model
            val_metrics = evaluate_split(
                eval_net,
                val_loader,
                schedule,
                device,
                eval_seed=seed + 999,
                use_amp=use_amp,
            )
            row["val_loss"] = val_metrics["loss"]
            row["val_mask_acc"] = val_metrics["mask_acc"]
            row["val_by_mask_rate"] = val_metrics["by_mask_rate"]

            if val_metrics["loss"] < best_val_loss:
                best_val_loss = val_metrics["loss"]
                best_epoch = epoch
                best_val_metrics = val_metrics
                torch.save(
                    {
                        "run_id": run_id,
                        "epoch": epoch,
                        "model_cfg": model_cfg,
                        "diffusion_cfg": diff_cfg,
                        "data_cfg": data_cfg,
                        "model_state_dict": model.state_dict(),
                        "ema_state_dict": ema_model.state_dict() if ema_model is not None else None,
                        "val_metrics": val_metrics,
                    },
                    run_dir / "best.pt",
                )

        history.append(row)
        if epoch == 1 or epoch == epochs or epoch % max(1, epochs // 10) == 0:
            v_str = (
                f"val_loss={row['val_loss']:.4f} val_acc={row['val_mask_acc']:.4f}"
                if "val_loss" in row
                else ""
            )
            print(
                f"  epoch {epoch:3d}/{epochs} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"| {v_str} | {row['elapsed_sec']:.2f}s",
                flush=True,
            )

    total_elapsed = round(time.perf_counter() - t_start_all, 2)

    # 保存末轮权重
    last_ckpt_path = run_dir / "last.pt"
    torch.save(
        {
            "run_id": run_id,
            "epoch": epochs,
            "model_cfg": model_cfg,
            "diffusion_cfg": diff_cfg,
            "data_cfg": data_cfg,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema_model.state_dict() if ema_model is not None else None,
            "val_metrics": best_val_metrics,
        },
        last_ckpt_path,
    )

    best_ckpt_path = run_dir / "best.pt"
    best_sha = sha256_file(best_ckpt_path)
    last_sha = sha256_file(last_ckpt_path)

    write_jsonl(run_dir / "train_log.jsonl", history)
    write_json(run_dir / "config.json", config)

    # 若启用了地域嵌入，基于最佳模型导出 11 省市嵌入相似度矩阵
    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    eval_model_cpu = build_denoiser(model_cfg)
    eval_model_cpu.load_state_dict(best_ckpt.get("ema_state_dict") or best_ckpt["model_state_dict"])
    region_sim = compute_region_embedding_similarity(eval_model_cpu)
    if region_sim is not None:
        write_json(run_dir / "region_embedding_similarity.json", region_sim)

    summary = {
        "n_parameters": n_params,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "val_split": val_split_name,
        "epochs": epochs,
        "total_train_seconds": total_elapsed,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_mask_acc": best_val_metrics.get("mask_acc"),
        "best_val_by_mask_rate": best_val_metrics.get("by_mask_rate"),
        "final_train_loss": history[-1]["train_loss"],
        "final_train_mask_acc": history[-1]["train_mask_acc"],
        "init_from": init_info,
    }

    outputs_meta: dict[str, Any] = {
        "run_dir": f"runs/{run_id}",
        "train_log": f"runs/{run_id}/train_log.jsonl",
        "best_checkpoint": f"runs/{run_id}/best.pt",
        "last_checkpoint": f"runs/{run_id}/last.pt",
    }
    if archive_results:
        outputs_meta["archived_results_dir"] = f"results/{run_id}"

    manifest = build_run_manifest(
        run_id=run_id,
        stage="train",
        repo_root=REPO_ROOT,
        data_meta=data_meta,
        config=config,
        command=command_str,
        seeds={"global_seed": seed, "train_noise_seed": seed + 101, "val_noise_seed": seed + 999},
        status="completed",
        outputs=outputs_meta,
        checkpoint={
            "best_path": f"runs/{run_id}/best.pt",
            "best_sha256": best_sha,
            "best_epoch": best_epoch,
            "last_path": f"runs/{run_id}/last.pt",
            "last_sha256": last_sha,
            "init_from": init_info,
        },
        summary_metrics=summary,
        notes=[
            "模型权重位于本地忽略目录 runs/<run_id>/，轻量化凭据与训练日志归档在 results/<run_id>/。",
            "验证损失在固定随机种子下计算，保证最佳 checkpoint 选取可复现。",
        ],
    )
    write_json(run_dir / "run.json", manifest)

    if archive_results:
        res_dir = REPO_ROOT / "results" / run_id
        res_dir.mkdir(parents=True, exist_ok=True)
        write_json(res_dir / "config.json", config)
        write_jsonl(res_dir / "train_log.jsonl", history)
        write_json(res_dir / "run.json", manifest)
        if region_sim is not None:
            write_json(res_dir / "region_embedding_similarity.json", region_sim)

    print(
        f"[{run_id}] DONE in {total_elapsed:.1f}s | best_epoch={best_epoch} "
        f"best_val_loss={best_val_loss:.4f} best_val_acc={best_val_metrics.get('mask_acc', 0):.4f} "
        f"| best.pt sha256={best_sha[:12]}",
        flush=True,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练或微调离散掩码扩散模型")
    parser.add_argument("--config", required=True, help="JSON 配置文件路径")
    parser.add_argument("--run-id", required=True, help="本次运行唯一 ID")
    parser.add_argument("--init-from", default=None, help="可选：用于 SFT 微调的预训练 checkpoint 路径")
    parser.add_argument("--no-archive", action="store_true", help="不写入 results/<run_id>/")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    config = read_json(cfg_path)
    cmd = "python -m src.model.train " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    train_from_config(
        config=config,
        run_id=args.run_id,
        init_from=args.init_from,
        archive_results=not args.no_archive,
        command_str=cmd,
    )


if __name__ == "__main__":
    main()
