# -*- coding: utf-8 -*-
"""配对带噪重建（扩散模型 + 频次基线）与纯噪声自由生成采样入口。

严格按 docs/interfaces.md 输出 UTF-8 JSONL（含 original / noised / reconstructed / baseline / generated）
与 run.json 实验凭据，并在结束前自动执行接口契约校验与诊断统计。

用法示例：
  python -m src.model.sample \
      --eval-config configs/m3_eval_protocol.json \
      --checkpoint runs/m2-transformer-13vol/best.pt \
      --run-id m3-transformer-13vol-eval
"""

from __future__ import annotations

import argparse
import random
import shlex
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from src.model.baseline import PositionalFrequencyBaseline
from src.model.constants import (
    ID_TO_METER,
    ID_TO_REGION,
    MASK,
    NULL_COND_ID,
    SEQ_LEN,
    meter_to_id,
    region_to_id,
)
from src.model.dataset import filter_records_by_split, load_records
from src.model.diffusion import NoiseSchedule, forward_sample, reverse_sample
from src.model.io_utils import (
    build_run_manifest,
    read_json,
    read_jsonl,
    sha256_file,
    validate_samples_records,
    write_json,
    write_jsonl,
)
from src.model.metrics import evaluate_samples_records
from src.model.networks import build_denoiser

REPO_ROOT = Path(__file__).resolve().parents[2]


def select_eval_records(
    records: list[dict[str, Any]],
    selection_cfg: dict[str, Any],
    seed: int,
) -> list[dict[str, Any]]:
    """按可复现策略从留出集挑选评估样本（默认按卷分层、每曲 1 窗，避免同曲重复偏置）。"""
    mode = selection_cfg.get("mode", "all")
    if mode == "all":
        return list(records)

    rng = random.Random(seed)
    if mode == "stratified_per_volume_one_per_song":
        songs_per_vol = int(selection_cfg.get("songs_per_volume", 20))
        by_vol_song: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for r in records:
            vol = r.get("_volume") or "default"
            by_vol_song[vol][r["song_id"]].append(r)

        chosen: list[dict[str, Any]] = []
        for vol in sorted(by_vol_song.keys()):
            song_ids = sorted(by_vol_song[vol].keys())
            rng.shuffle(song_ids)
            picked_songs = sorted(song_ids[: min(songs_per_vol, len(song_ids))])
            for sid in picked_songs:
                # 固定选该曲按 start_step 排序后的第一个可用窗口，保证确定性
                wins = sorted(by_vol_song[vol][sid], key=lambda x: (int(x["start_step"]), x["sample_id"]))
                chosen.append(wins[0])
        return chosen

    if mode == "random_songs":
        max_songs = int(selection_cfg.get("max_songs", 200))
        by_song: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in records:
            by_song[r["song_id"]].append(r)
        song_ids = sorted(by_song.keys())
        rng.shuffle(song_ids)
        picked = sorted(song_ids[: min(max_songs, len(song_ids))])
        chosen = []
        for sid in picked:
            wins = sorted(by_song[sid], key=lambda x: (int(x["start_step"]), x["sample_id"]))
            chosen.append(wins[0])
        return chosen

    raise ValueError(f"未知样本筛选模式：{mode!r}")


def _batch_reverse_sample(
    model: torch.nn.Module,
    x_starts: list[list[int]],
    t_start: int,
    schedule: NoiseSchedule,
    sample_seeds: list[int],
    region_ids: list[int] | None,
    meter_ids: list[int] | None,
    cfg_scale: float,
    temperature: float,
    top_p: float,
    device: torch.device,
    batch_size: int = 256,
) -> list[list[int]]:
    """按批量在 GPU 上执行反向采样，并按 ``sample_seeds`` 为每条样本独立绑定种子以保证单样本精确复现。"""
    outputs: list[list[int]] = []
    n = len(x_starts)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x_in = torch.tensor(x_starts[start:end], dtype=torch.long, device=device)
        r_t = (
            torch.tensor(region_ids[start:end], dtype=torch.long, device=device)
            if region_ids is not None
            else None
        )
        m_t = (
            torch.tensor(meter_ids[start:end], dtype=torch.long, device=device)
            if meter_ids is not None
            else None
        )
        x_out = reverse_sample(
            model=model,
            x_start=x_in,
            t_start=t_start,
            schedule=schedule,
            region_id=r_t,
            meter_id=m_t,
            cfg_scale=cfg_scale,
            temperature=temperature,
            top_p=top_p,
            sample_seeds=sample_seeds[start:end],
        )
        outputs.extend(x_out.detach().cpu().tolist())
    return outputs


def run_sampling(
    eval_cfg: dict[str, Any],
    checkpoint_path: str | Path,
    run_id: str,
    shared_noised_from: str | Path | None = None,
    archive_results: bool = True,
    archive_samples: bool = True,
    command_str: str = "",
) -> dict[str, Any]:
    t0_all = time.perf_counter()
    device_req = eval_cfg.get("device", "auto")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device_req == "auto" else torch.device(device_req)

    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.is_absolute():
        ckpt_p = REPO_ROOT / ckpt_p
    ckpt_sha = sha256_file(ckpt_p)
    ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)

    model_cfg = ckpt["model_cfg"]
    diff_cfg = ckpt["diffusion_cfg"]
    schedule = NoiseSchedule(
        num_steps=int(diff_cfg.get("num_steps", 32)),
        kind=str(diff_cfg.get("schedule", "linear")),
    )
    model = build_denoiser(model_cfg).to(device)
    state_dict = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()

    data_cfg = eval_cfg["data"]
    data_path = REPO_ROOT / data_cfg["path"] if not Path(data_cfg["path"]).is_absolute() else Path(data_cfg["path"])
    records, data_meta = load_records(data_path, volumes=data_cfg.get("volumes", "all"), repo_root=REPO_ROOT)

    train_records = filter_records_by_split(records, data_cfg.get("train_split", "train"))
    eval_split = data_cfg.get("eval_split", "test")
    eval_pool = filter_records_by_split(records, eval_split)
    if not eval_pool:
        eval_pool = train_records
        eval_split = data_cfg.get("train_split", "train")

    record_by_sid = {r["sample_id"]: r for r in records}
    sid_to_song_id = {r["sample_id"]: r["song_id"] for r in records}

    # 拟合训练集位置频次基线
    baseline_smoothing = float(eval_cfg.get("baseline", {}).get("smoothing", 0.0))
    baseline = PositionalFrequencyBaseline.fit([r["tokens"] for r in train_records], smoothing=baseline_smoothing)

    sampling_cfg = eval_cfg["sampling"]
    seed_base = int(eval_cfg.get("seed", 20261206))
    temperature = float(sampling_cfg.get("temperature", 1.0))
    top_p = float(sampling_cfg.get("top_p", 1.0))
    cfg_scale = float(sampling_cfg.get("cfg_scale", 1.0))
    use_source_cond = bool(sampling_cfg.get("use_source_condition", getattr(model, "is_conditional", False)))
    target_mask_rates = [float(r) for r in sampling_cfg.get("target_mask_rates", [0.25, 0.50, 0.75])]
    noise_seeds_per_sample = int(sampling_cfg.get("noise_seeds_per_sample", 1))
    num_generated = int(sampling_cfg.get("num_generated", 100))

    all_output_records: list[dict[str, Any]] = []
    out_counter = 0

    def next_oid(prefix: str) -> str:
        nonlocal out_counter
        out_counter += 1
        return f"{prefix}-{out_counter:05d}"

    # ------------------------------------------------------------------
    # 1. 带噪重建：支持复用外部共享带噪输入（便于多架构在完全相同的掩码上配对对比）
    # ------------------------------------------------------------------
    shared_ref_info = None
    is_cond_model = getattr(model, "is_conditional", False)
    eff_recon_cfg = cfg_scale if (is_cond_model and use_source_cond) else 1.0

    # 先收集待重建条目，再按 t_step 分组批量在 GPU 上采样
    pending_recons: list[dict[str, Any]] = []
    if shared_noised_from is not None:
        ref_p = Path(shared_noised_from)
        if not ref_p.is_absolute():
            ref_p = REPO_ROOT / ref_p
        ref_recs = read_jsonl(ref_p)
        shared_ref_info = {"path": str(shared_noised_from), "sha256": sha256_file(ref_p)}

        orig_refs = [r for r in ref_recs if r["variant"] == "original"]
        noised_refs = [r for r in ref_recs if r["variant"] == "noised"]
        baseline_refs = [r for r in ref_recs if r["variant"] == "baseline"]
        baseline_by_nid = {r["noise_id"]: r for r in baseline_refs}

        for r in orig_refs:
            rec = dict(r)
            rec["run_id"] = run_id
            rec["output_id"] = next_oid("orig")
            all_output_records.append(rec)

        for n_idx, n_ref in enumerate(noised_refs):
            nid = n_ref["noise_id"]
            sid = n_ref["source_sample_id"]
            t_step = int(n_ref["t"])
            target_rate = float(n_ref["target_mask_rate"])
            actual_rate = float(n_ref["actual_mask_rate"])
            noised_toks = list(n_ref["tokens"])

            noised_rec = dict(n_ref)
            noised_rec["run_id"] = run_id
            noised_rec["output_id"] = next_oid("noised")
            all_output_records.append(noised_rec)

            src_meta = record_by_sid.get(sid, {})
            r_id = src_meta.get("_region_id", NULL_COND_ID) if use_source_cond else NULL_COND_ID
            m_id = src_meta.get("_meter_id", NULL_COND_ID) if use_source_cond else NULL_COND_ID
            recon_seed = seed_base + 100000 + n_idx

            if nid in baseline_by_nid:
                base_rec = dict(baseline_by_nid[nid])
                base_rec["run_id"] = run_id
                base_rec["output_id"] = next_oid("base")
            else:
                base_seed = seed_base + 200000 + n_idx
                b_gen = torch.Generator(device="cpu")
                b_gen.manual_seed(base_seed)
                base_toks = baseline.reconstruct(torch.tensor(noised_toks, dtype=torch.long), generator=b_gen).tolist()
                base_rec = {
                    "run_id": run_id,
                    "output_id": next_oid("base"),
                    "variant": "baseline",
                    "source_sample_id": sid,
                    "noise_id": nid,
                    "t": t_step,
                    "target_mask_rate": target_rate,
                    "actual_mask_rate": actual_rate,
                    "sample_seed": base_seed,
                    "tokens": base_toks,
                }

            pending_recons.append({
                "source_sample_id": sid,
                "noise_id": nid,
                "t": t_step,
                "target_mask_rate": target_rate,
                "actual_mask_rate": actual_rate,
                "noised_tokens": noised_toks,
                "region_id": r_id,
                "meter_id": m_id,
                "recon_seed": recon_seed,
                "base_rec": base_rec,
            })
    else:
        selected = select_eval_records(eval_pool, eval_cfg.get("selection", {"mode": "all"}), seed=seed_base)
        for r in selected:
            all_output_records.append({
                "run_id": run_id,
                "output_id": next_oid("orig"),
                "variant": "original",
                "source_sample_id": r["sample_id"],
                "song_id": r["song_id"],
                "group_id": r["group_id"],
                "meter": r["meter"],
                "tonic": r.get("tonic"),
                "region": r.get("_region"),
                "tokens": list(r["tokens"]),
            })

        noise_idx = 0
        for rate in target_mask_rates:
            t_step = schedule.step_for_mask_rate(rate)
            for s_idx, r in enumerate(selected):
                x0_cpu = torch.tensor(r["tokens"], dtype=torch.long)
                r_id = r.get("_region_id", NULL_COND_ID) if use_source_cond else NULL_COND_ID
                m_id = r.get("_meter_id", NULL_COND_ID) if use_source_cond else NULL_COND_ID

                for k in range(noise_seeds_per_sample):
                    noise_seed = seed_base + 10000 + int(round(rate * 100)) * 100000 + s_idx * 100 + k
                    n_gen = torch.Generator(device="cpu")
                    n_gen.manual_seed(noise_seed)
                    noised_cpu = forward_sample(x0_cpu, t_step, schedule, generator=n_gen)
                    noised_toks = noised_cpu.tolist()
                    actual_rate = round(sum(1 for tok in noised_toks if tok == MASK) / SEQ_LEN, 6)
                    nid = f"n-r{int(round(rate * 100)):02d}-s{s_idx:04d}-k{k}"

                    all_output_records.append({
                        "run_id": run_id,
                        "output_id": next_oid("noised"),
                        "variant": "noised",
                        "source_sample_id": r["sample_id"],
                        "noise_id": nid,
                        "t": t_step,
                        "target_mask_rate": rate,
                        "actual_mask_rate": actual_rate,
                        "noise_seed": noise_seed,
                        "tokens": noised_toks,
                    })

                    base_seed = seed_base + 200000 + noise_idx
                    b_gen = torch.Generator(device="cpu")
                    b_gen.manual_seed(base_seed)
                    base_toks = baseline.reconstruct(noised_cpu, generator=b_gen).tolist()
                    base_rec = {
                        "run_id": run_id,
                        "output_id": next_oid("base"),
                        "variant": "baseline",
                        "source_sample_id": r["sample_id"],
                        "noise_id": nid,
                        "t": t_step,
                        "target_mask_rate": rate,
                        "actual_mask_rate": actual_rate,
                        "sample_seed": base_seed,
                        "tokens": base_toks,
                    }

                    pending_recons.append({
                        "source_sample_id": r["sample_id"],
                        "noise_id": nid,
                        "t": t_step,
                        "target_mask_rate": rate,
                        "actual_mask_rate": actual_rate,
                        "noised_tokens": noised_toks,
                        "region_id": r_id,
                        "meter_id": m_id,
                        "recon_seed": seed_base + 100000 + noise_idx,
                        "base_rec": base_rec,
                    })
                    noise_idx += 1

    # 按时间步 t 分组批量推理，显著加速采样且单样本种子完全独立
    by_t: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for item in pending_recons:
        by_t[item["t"]].append(item)

    for t_step in sorted(by_t.keys()):
        items = by_t[t_step]
        recon_batch = _batch_reverse_sample(
            model=model,
            x_starts=[it["noised_tokens"] for it in items],
            t_start=t_step,
            schedule=schedule,
            sample_seeds=[it["recon_seed"] for it in items],
            region_ids=[it["region_id"] for it in items] if is_cond_model else None,
            meter_ids=[it["meter_id"] for it in items] if is_cond_model else None,
            cfg_scale=eff_recon_cfg,
            temperature=temperature,
            top_p=top_p,
            device=device,
        )
        for it, recon_toks in zip(items, recon_batch):
            recon_rec: dict[str, Any] = {
                "run_id": run_id,
                "output_id": next_oid("recon"),
                "variant": "reconstructed",
                "source_sample_id": it["source_sample_id"],
                "noise_id": it["noise_id"],
                "t": it["t"],
                "target_mask_rate": it["target_mask_rate"],
                "actual_mask_rate": it["actual_mask_rate"],
                "sample_seed": it["recon_seed"],
                "tokens": recon_toks,
            }
            if is_cond_model:
                recon_rec["cond_region"] = ID_TO_REGION.get(it["region_id"])
                recon_rec["cond_meter"] = ID_TO_METER.get(it["meter_id"])
                recon_rec["cfg_scale"] = eff_recon_cfg
            all_output_records.append(recon_rec)
            all_output_records.append(it["base_rec"])

    # ------------------------------------------------------------------
    # 2. 自由生成（全 MASK 起步，t = T，按批量推理）
    # ------------------------------------------------------------------
    gen_regions_cfg = sampling_cfg.get("generated_regions")  # 可选：列表或 null
    gen_meter_cfg = sampling_cfg.get("generated_meter")      # 可选："2/4" / "4/4" / null

    if num_generated > 0:
        all_mask = [MASK] * SEQ_LEN
        gen_seeds = [seed_base + 500000 + g_idx for g_idx in range(num_generated)]
        cond_reg_names = [
            (gen_regions_cfg[g_idx % len(gen_regions_cfg)] if (is_cond_model and gen_regions_cfg) else None)
            for g_idx in range(num_generated)
        ]
        r_ids_gen = [region_to_id(rn) for rn in cond_reg_names] if is_cond_model else None
        m_ids_gen = [meter_to_id(gen_meter_cfg)] * num_generated if is_cond_model else None
        has_any_cond = is_cond_model and (any(rn is not None for rn in cond_reg_names) or gen_meter_cfg is not None)
        eff_gen_cfg = cfg_scale if has_any_cond else 1.0

        gen_batch = _batch_reverse_sample(
            model=model,
            x_starts=[all_mask] * num_generated,
            t_start=schedule.num_steps,
            schedule=schedule,
            sample_seeds=gen_seeds,
            region_ids=r_ids_gen,
            meter_ids=m_ids_gen,
            cfg_scale=eff_gen_cfg,
            temperature=temperature,
            top_p=top_p,
            device=device,
        )

        for g_idx, gen_toks in enumerate(gen_batch):
            gen_rec: dict[str, Any] = {
                "run_id": run_id,
                "output_id": next_oid("gen"),
                "variant": "generated",
                "source_sample_id": None,
                "sample_seed": gen_seeds[g_idx],
                "tokens": gen_toks,
            }
            if is_cond_model:
                gen_rec["cond_region"] = cond_reg_names[g_idx]
                gen_rec["cond_meter"] = gen_meter_cfg
                gen_rec["cfg_scale"] = eff_gen_cfg
            all_output_records.append(gen_rec)

    # ------------------------------------------------------------------
    # 3. 硬接口契约校验 + 诊断统计
    # ------------------------------------------------------------------
    validation_report = validate_samples_records(all_output_records)
    metrics_summary = evaluate_samples_records(
        all_output_records,
        train_tokens_list=[r["tokens"] for r in train_records],
        sample_id_to_song_id=sid_to_song_id,
    )

    # ------------------------------------------------------------------
    # 4. 可选：跨地域风格对照补全（同一带噪输入，分别按不同地域条件补全）
    # ------------------------------------------------------------------
    cross_region_cases: list[dict[str, Any]] = []
    cr_cfg = eval_cfg.get("cross_region_demo")
    if cr_cfg and getattr(model, "is_conditional", False):
        cr_regions = list(cr_cfg.get("regions", [None, "shaanxi", "guangdong", "sichuan", "henan"]))
        cr_n_cases = int(cr_cfg.get("num_cases", 6))
        cr_mask_rate = float(cr_cfg.get("target_mask_rate", 0.50))
        noised_cands = [
            r for r in all_output_records
            if r["variant"] == "noised" and abs(float(r["target_mask_rate"]) - cr_mask_rate) < 1e-6
        ][:cr_n_cases]
        for c_idx, n_rec in enumerate(noised_cands):
            orig = record_by_sid.get(n_rec["source_sample_id"])
            item: dict[str, Any] = {
                "source_sample_id": n_rec["source_sample_id"],
                "source_region": orig.get("_region") if orig else None,
                "meter": orig.get("meter") if orig else None,
                "noise_id": n_rec["noise_id"],
                "t": n_rec["t"],
                "target_mask_rate": n_rec["target_mask_rate"],
                "actual_mask_rate": n_rec["actual_mask_rate"],
                "original_tokens": orig["tokens"] if orig else None,
                "noised_tokens": n_rec["tokens"],
                "reconstructions_by_region": {},
            }
            m_id = orig.get("_meter_id", NULL_COND_ID) if orig else NULL_COND_ID
            for r_i, reg_name in enumerate(cr_regions):
                r_id = region_to_id(reg_name)
                eff_cfg = float(cr_cfg.get("cfg_scale", cfg_scale)) if reg_name is not None else 1.0
                c_seed = seed_base + 900000 + c_idx * 100 + r_i
                toks = _batch_reverse_sample(
                    model=model,
                    x_starts=[n_rec["tokens"]],
                    t_start=int(n_rec["t"]),
                    schedule=schedule,
                    sample_seeds=[c_seed],
                    region_ids=[r_id],
                    meter_ids=[m_id],
                    cfg_scale=eff_cfg,
                    temperature=temperature,
                    top_p=top_p,
                    device=device,
                )[0]
                label = reg_name if reg_name is not None else "unconditional"
                item["reconstructions_by_region"][label] = {
                    "sample_seed": c_seed,
                    "cfg_scale": eff_cfg,
                    "tokens": toks,
                }
            cross_region_cases.append(item)

    elapsed = round(time.perf_counter() - t0_all, 2)
    run_dir = REPO_ROOT / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    samples_path = run_dir / "samples.jsonl"
    write_jsonl(samples_path, all_output_records)
    samples_sha = sha256_file(samples_path)
    baseline.save(run_dir / "baseline.json")
    write_json(run_dir / "metrics_summary.json", metrics_summary)
    write_json(run_dir / "validation.json", validation_report)
    if cross_region_cases:
        write_jsonl(run_dir / "cross_region_cases.jsonl", cross_region_cases)

    outputs_meta: dict[str, Any] = {
        "run_dir": f"runs/{run_id}",
        "samples_jsonl": f"runs/{run_id}/samples.jsonl",
        "samples_sha256": samples_sha,
        "metrics_summary": f"runs/{run_id}/metrics_summary.json",
        "baseline_model": f"runs/{run_id}/baseline.json",
    }
    if archive_results:
        outputs_meta["archived_results_dir"] = f"results/{run_id}"
        if archive_samples:
            outputs_meta["archived_samples_jsonl"] = f"results/{run_id}/samples.jsonl"

    manifest = build_run_manifest(
        run_id=run_id,
        stage="sample",
        repo_root=REPO_ROOT,
        data_meta=data_meta,
        config={
            "eval_config": eval_cfg,
            "model_config": model_cfg,
            "diffusion_config": diff_cfg,
            "shared_noised_from": shared_ref_info,
        },
        command=command_str,
        seeds={
            "base_seed": seed_base,
            "noise_seeds_per_sample": noise_seeds_per_sample,
            "num_generated": num_generated,
        },
        status="completed",
        outputs=outputs_meta,
        checkpoint={
            "path": str(checkpoint_path),
            "sha256": ckpt_sha,
            "train_run_id": ckpt.get("run_id"),
            "epoch": ckpt.get("epoch"),
        },
        summary_metrics={
            "elapsed_seconds": elapsed,
            "validation": validation_report,
            "diagnostics": metrics_summary,
        },
        notes=[
            "所有输出已通过 validate_samples_records 契约硬校验（零 MASK、可见位保持、配对键完整）。",
            "保留模型原始输出；孤立 HOLD 次数已如实记录，未对落盘 tokens 做后处理修改。",
        ],
    )
    write_json(run_dir / "run.json", manifest)

    if archive_results:
        res_dir = REPO_ROOT / "results" / run_id
        res_dir.mkdir(parents=True, exist_ok=True)
        write_json(res_dir / "run.json", manifest)
        write_json(res_dir / "metrics_summary.json", metrics_summary)
        write_json(res_dir / "validation.json", validation_report)
        if archive_samples:
            write_jsonl(res_dir / "samples.jsonl", all_output_records)
        if cross_region_cases:
            write_jsonl(res_dir / "cross_region_cases.jsonl", cross_region_cases)

    print(
        f"[{run_id}] SAMPLE DONE in {elapsed:.1f}s | records={len(all_output_records)} "
        f"| counts={metrics_summary['counts_by_variant']} | samples_sha={samples_sha[:12]}",
        flush=True,
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="执行配对带噪重建与自由生成采样")
    parser.add_argument("--eval-config", required=True, help="评估协议 JSON 配置路径")
    parser.add_argument("--checkpoint", required=True, help="已训练模型 checkpoint 路径")
    parser.add_argument("--run-id", required=True, help="本次采样运行唯一 ID")
    parser.add_argument("--shared-noised-from", default=None, help="可选：复用已有 samples.jsonl 中的带噪输入与基线")
    parser.add_argument("--no-archive", action="store_true", help="不写入 results/<run_id>/")
    parser.add_argument("--no-archive-samples", action="store_true", help="不将 samples.jsonl 复制到 results/<run_id>/")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_p = Path(args.eval_config)
    if not cfg_p.is_absolute():
        cfg_p = REPO_ROOT / cfg_p
    eval_cfg = read_json(cfg_p)
    cmd = "python -m src.model.sample " + " ".join(shlex.quote(a) for a in sys.argv[1:])
    run_sampling(
        eval_cfg=eval_cfg,
        checkpoint_path=args.checkpoint,
        run_id=args.run_id,
        shared_noised_from=args.shared_noised_from,
        archive_results=not args.no_archive,
        archive_samples=not args.no_archive_samples,
        command_str=cmd,
    )


if __name__ == "__main__":
    main()
