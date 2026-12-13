# -*- coding: utf-8 -*-
"""B（扩散模型与采样）核心契约与边界单元测试。

运行方式：
  python -m unittest discover -s tests -v

覆盖 CONTRIBUTING.md 要求的全部「模型/采样」验收口径：
1. 前向加噪边界：t=0 零掩码、t=T 全 MASK、单步转移单调吸收、闭式与逐步边际分布一致；
2. 反向采样不变量：可见位置全程保持不变、最终输出零 MASK、值域严格落在 0..129；
3. 双架构与条件模式：Conv1DDenoiser、TransformerDenoiser、条件+CFG 路径前向与采样正常；
4. 位置频次基线：可见位置保持、零 MASK、仅产生训练集出现过的 token（smoothing=0）；
5. 样本清单硬校验与诊断指标：validate_samples_records、孤立 HOLD 计数、旋律轮廓特征与移调等价键；
6. 13 卷真实清单与 fixture 加载：零 group 跨 split 泄漏、字段齐全。
"""

from __future__ import annotations

import unittest
from pathlib import Path

import torch

from src.model.baseline import PositionalFrequencyBaseline
from src.model.constants import CLEAN_VOCAB_SIZE, HOLD, MASK, REST, SEQ_LEN
from src.model.dataset import load_records
from src.model.diffusion import (
    NoiseSchedule,
    forward_sample,
    forward_step,
    masked_cross_entropy_loss,
    reverse_sample,
)
from src.model.io_utils import validate_samples_records
from src.model.metrics import (
    count_orphan_holds,
    extract_contour_features,
    transposition_invariant_key,
)
from src.model.networks import build_denoiser

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestDiffusionContract(unittest.TestCase):
    def test_schedule_boundaries_and_probabilities(self) -> None:
        for kind in ("linear", "cosine"):
            sched = NoiseSchedule(num_steps=32, kind=kind)
            alphas = sched.alphas()
            self.assertEqual(len(alphas), 33)
            self.assertAlmostEqual(alphas[0], 1.0, places=9)
            self.assertAlmostEqual(alphas[-1], 0.0, places=9)
            # 严格单调递减
            for t in range(1, 33):
                self.assertGreaterEqual(alphas[t - 1], alphas[t])
                p_f = sched.forward_step_mask_prob(t)
                p_r = sched.reverse_unmask_prob(t)
                self.assertGreaterEqual(p_f, 0.0)
                self.assertLessEqual(p_f, 1.0)
                self.assertGreaterEqual(p_r, 0.0)
                self.assertLessEqual(p_r, 1.0)
            # t=1 必须 100% 解掩码以保证最终零 MASK
            self.assertAlmostEqual(sched.reverse_unmask_prob(1), 1.0, places=9)

        linear = NoiseSchedule(num_steps=32, kind="linear")
        self.assertEqual(linear.step_for_mask_rate(0.25), 8)
        self.assertEqual(linear.step_for_mask_rate(0.50), 16)
        self.assertEqual(linear.step_for_mask_rate(0.75), 24)
        self.assertEqual(linear.step_for_mask_rate(1.00), 32)

    def test_forward_boundaries_absorption_and_marginal_consistency(self) -> None:
        sched = NoiseSchedule(num_steps=32, kind="linear")
        gen = torch.Generator().manual_seed(42)
        x0 = torch.randint(48, 84, (2000, SEQ_LEN), generator=gen)

        # t=0 严格无掩码；t=T 严格全 MASK
        x_zero = forward_sample(x0, 0, sched, generator=gen)
        self.assertTrue(torch.equal(x_zero, x0))
        x_full = forward_sample(x0, 32, sched, generator=gen)
        self.assertTrue((x_full == MASK).all().item())

        # 逐步前向转移：严格单调吸收（一旦 MASK 永不恢复）且边际掩码率与 1 - a_t 一致
        x = x0.clone()
        for t in range(1, 33):
            prev_masked = x == MASK
            x = forward_step(x, t, sched, generator=gen)
            curr_masked = x == MASK
            self.assertTrue((curr_masked | ~prev_masked).all().item())
            if t in (8, 16, 24):
                emp_rate = float(curr_masked.float().mean().item())
                self.assertAlmostEqual(emp_rate, sched.target_mask_rate(t), delta=0.015)
        self.assertTrue((x == MASK).all().item())

        # 批量随机时间步边界
        t_vec = torch.tensor([0, 16, 32], dtype=torch.long)
        x_b = forward_sample(x0[:3], t_vec, sched, generator=gen)
        self.assertTrue(torch.equal(x_b[0], x0[0]))
        self.assertTrue((x_b[2] == MASK).all().item())

    def test_reverse_sample_invariants_both_architectures_and_cfg(self) -> None:
        sched = NoiseSchedule(num_steps=32, kind="linear")
        x0 = torch.tensor(
            [[60, 129, 62, 129, 64, 129, 128, 128] * 4] * 3,
            dtype=torch.long,
        )
        configs = [
            {"arch": "conv1d", "d_model": 64, "num_layers": 4, "use_region": False, "use_meter": False},
            {"arch": "transformer", "d_model": 64, "num_layers": 2, "n_heads": 4, "use_region": False, "use_meter": False},
            {"arch": "transformer", "d_model": 64, "num_layers": 2, "n_heads": 4, "use_region": True, "use_meter": True},
        ]

        for cfg in configs:
            model = build_denoiser(cfg)
            model.eval()
            gen = torch.Generator().manual_seed(123)
            x_noised = forward_sample(x0, 16, sched, generator=gen)
            visible_mask = x_noised != MASK

            r_ids = torch.tensor([1, 2, 0], dtype=torch.long) if cfg["use_region"] else None
            m_ids = torch.tensor([1, 2, 0], dtype=torch.long) if cfg["use_meter"] else None

            # 1. 带噪重建：可见位置保持 + 零 MASK + 同种子确定性复现
            g1 = torch.Generator().manual_seed(777)
            rec1 = reverse_sample(
                model, x_noised, 16, sched,
                region_id=r_ids, meter_id=m_ids,
                cfg_scale=1.5 if cfg["use_region"] else 1.0,
                generator=g1,
            )
            g2 = torch.Generator().manual_seed(777)
            rec2 = reverse_sample(
                model, x_noised, 16, sched,
                region_id=r_ids, meter_id=m_ids,
                cfg_scale=1.5 if cfg["use_region"] else 1.0,
                generator=g2,
            )
            self.assertTrue(torch.equal(rec1, rec2))
            self.assertEqual(int((rec1 == MASK).sum().item()), 0)
            self.assertTrue(((rec1 >= 0) & (rec1 < CLEAN_VOCAB_SIZE)).all().item())
            self.assertTrue(torch.equal(rec1[visible_mask], x_noised[visible_mask]))

            # 2. 全 MASK 自由生成：零 MASK + 合法词表
            all_mask = torch.full((2, SEQ_LEN), MASK, dtype=torch.long)
            g3 = torch.Generator().manual_seed(888)
            gen_out = reverse_sample(
                model, all_mask, 32, sched,
                region_id=r_ids[:2] if r_ids is not None else None,
                meter_id=m_ids[:2] if m_ids is not None else None,
                cfg_scale=1.5 if cfg["use_region"] else 1.0,
                generator=g3,
            )
            self.assertEqual(int((gen_out == MASK).sum().item()), 0)
            self.assertTrue(((gen_out >= 0) & (gen_out < CLEAN_VOCAB_SIZE)).all().item())

            # 3. 批量 sample_seeds 与逐条单样本采样严格逐位置一致
            batched = reverse_sample(
                model, x_noised[:2], 16, sched,
                region_id=r_ids[:2] if r_ids is not None else None,
                meter_id=m_ids[:2] if m_ids is not None else None,
                cfg_scale=1.5 if cfg["use_region"] else 1.0,
                sample_seeds=[1001, 2002],
            )
            single0 = reverse_sample(
                model, x_noised[0:1], 16, sched,
                region_id=r_ids[0:1] if r_ids is not None else None,
                meter_id=m_ids[0:1] if m_ids is not None else None,
                cfg_scale=1.5 if cfg["use_region"] else 1.0,
                sample_seeds=[1001],
            )
            single1 = reverse_sample(
                model, x_noised[1:2], 16, sched,
                region_id=r_ids[1:2] if r_ids is not None else None,
                meter_id=m_ids[1:2] if m_ids is not None else None,
                cfg_scale=1.5 if cfg["use_region"] else 1.0,
                sample_seeds=[2002],
            )
            self.assertTrue(torch.equal(batched[0:1], single0))
            self.assertTrue(torch.equal(batched[1:2], single1))

    def test_masked_ce_loss_ignores_visible_positions(self) -> None:
        x0 = torch.tensor([[60, 62, 64, 129]], dtype=torch.long)
        x_t = torch.tensor([[60, MASK, 64, MASK]], dtype=torch.long)
        logits = torch.zeros((1, 4, CLEAN_VOCAB_SIZE), dtype=torch.float32)
        # 在掩码位置给正确类高分，在可见位置给错误类高分
        logits[0, 0, 128] = 100.0
        logits[0, 1, 62] = 20.0
        logits[0, 2, 128] = 100.0
        logits[0, 3, 129] = 20.0
        loss, acc, n_m = masked_cross_entropy_loss(logits, x0, x_t)
        self.assertEqual(n_m, 2)
        self.assertAlmostEqual(acc, 1.0, places=6)
        self.assertLess(float(loss.item()), 1e-4)

    def test_positional_baseline_invariants(self) -> None:
        seqs = [
            [60, 129, 62, 129] * 8,
            [64, 129, 67, 128] * 8,
        ]
        base = PositionalFrequencyBaseline.fit(seqs, smoothing=0.0)
        noised = torch.tensor([60, MASK, MASK, 129] * 8, dtype=torch.long)
        gen = torch.Generator().manual_seed(99)
        rec = base.reconstruct(noised, generator=gen)
        self.assertEqual(int((rec == MASK).sum().item()), 0)
        vis = noised != MASK
        self.assertTrue(torch.equal(rec[vis], noised[vis]))
        # smoothing=0 时 pos=1 只能采到 129
        self.assertEqual(int(rec[1].item()), 129)

    def test_metrics_orphan_hold_contour_and_transposition_key(self) -> None:
        # 首格 HOLD + REST 后两格 HOLD = 3 个孤立 HOLD
        seq = [HOLD, 60, HOLD, REST, HOLD, HOLD, 64, 64, 62]
        self.assertEqual(count_orphan_holds(seq), 3)

        # 起音序列：[60, 64, 64, 62] -> 音程 [+4, 0, -2]
        # 音域=4, 平均绝对音程=(4+0+2)/3=2.0, 上行=1/3, 下行=1/3, 非零方向[+1,-1]反转=1/1=1.0
        feats = extract_contour_features(seq)
        self.assertEqual(feats["onset_count"], 4)
        self.assertAlmostEqual(feats["pitch_range"], 4.0)
        self.assertAlmostEqual(feats["mean_abs_interval"], 2.0)
        self.assertAlmostEqual(feats["asc_ratio"], 1.0 / 3.0)
        self.assertAlmostEqual(feats["desc_ratio"], 1.0 / 3.0)
        self.assertAlmostEqual(feats["reversal_ratio"], 1.0)

        # 移调等价键：整体移高 5 半音后键相同
        a = [60, HOLD, 62, REST, 64]
        b = [65, HOLD, 67, REST, 69]
        self.assertEqual(transposition_invariant_key(a), transposition_invariant_key(b))

    def test_samples_validator_catches_visible_mutation_and_mask_leak(self) -> None:
        orig = [60, 129, 62, 129] * 8
        noised = [MASK if i % 4 == 0 else orig[i] for i in range(SEQ_LEN)]
        good_records = [
            {"run_id": "r1", "output_id": "o1", "variant": "original", "source_sample_id": "s1", "tokens": orig},
            {
                "run_id": "r1", "output_id": "n1", "variant": "noised", "source_sample_id": "s1",
                "noise_id": "nid1", "t": 8, "target_mask_rate": 0.25, "actual_mask_rate": 0.25,
                "noise_seed": 1, "tokens": noised,
            },
            {
                "run_id": "r1", "output_id": "rec1", "variant": "reconstructed", "source_sample_id": "s1",
                "noise_id": "nid1", "t": 8, "target_mask_rate": 0.25, "actual_mask_rate": 0.25,
                "sample_seed": 2, "tokens": orig,
            },
            {
                "run_id": "r1", "output_id": "g1", "variant": "generated",
                "source_sample_id": None, "sample_seed": 3, "tokens": orig,
            },
        ]
        rep = validate_samples_records(good_records)
        self.assertTrue(rep["valid"])

        # 篡改可见位置必须被拦截
        bad_vis = [dict(r) for r in good_records]
        mutated = list(orig)
        mutated[1] = 65  # pos=1 在 noised 中是可见的 129
        bad_vis[2] = dict(bad_vis[2], tokens=mutated)
        with self.assertRaises(ValueError):
            validate_samples_records(bad_vis)

        # 生成结果残留 MASK 必须被拦截
        bad_mask = [dict(r) for r in good_records]
        leaked = list(orig)
        leaked[0] = MASK
        bad_mask[3] = dict(bad_mask[3], tokens=leaked)
        with self.assertRaises(ValueError):
            validate_samples_records(bad_mask)

    def test_load_fixture_and_real_manifests(self) -> None:
        fix_recs, fix_meta = load_records(REPO_ROOT / "data/fixtures/fixture-01.jsonl", repo_root=REPO_ROOT)
        self.assertEqual(len(fix_recs), 6)
        self.assertEqual(fix_meta["data_kind"], "fixture")
        self.assertEqual(fix_meta["leaked_groups"], 0)

        real_recs, real_meta = load_records(REPO_ROOT / "data/manifests", volumes="all", repo_root=REPO_ROOT)
        self.assertEqual(len(real_recs), 33488)
        self.assertEqual(real_meta["data_kind"], "real")
        self.assertEqual(real_meta["leaked_groups"], 0)
        self.assertEqual(real_meta["splits"]["train"]["samples"], 26789)
        self.assertEqual(real_meta["splits"]["val"]["samples"], 3348)
        self.assertEqual(real_meta["splits"]["test"]["samples"], 3351)


if __name__ == "__main__":
    unittest.main()
