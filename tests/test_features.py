# -*- coding: utf-8 -*-
"""C 特征与统计 · 特征定义与配对口径的单元测试。

CONTRIBUTING「分析/图表」要求：**合成样本上的特征定义检查**、配对键和样本数对齐。
本文件用合成 token 序列逐条固定 ``docs/research-plan.md`` §4 的定义，并在真实上游
样本上与 B 的自检实现（``src/model/metrics.py``）逐条对齐，确认两人独立实现同一口径。

运行::

    python -m unittest tests.test_features -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.analysis import features as F  # noqa: E402
from src.analysis.io import (  # noqa: E402
    build_generated,
    build_trials,
    load_manifest_records,
    load_run_samples,
)

MASK, REST, HOLD = F.MASK, F.REST, F.HOLD


class TestContourDefinitions(unittest.TestCase):
    """逐条固定主指标定义。"""

    def test_no_onset_is_all_missing(self):
        f = F.extract_contour_features([REST] * 8)
        self.assertEqual(f["onset_count"], 0)
        for name in F.CONTOUR_FEATURES:
            self.assertIsNone(f[name], name)

    def test_single_onset_only_range(self):
        f = F.extract_contour_features([60, HOLD, REST])
        self.assertEqual(f["onset_count"], 1)
        self.assertEqual(f["pitch_range"], 0.0)
        self.assertIsNone(f["mean_abs_interval"])
        self.assertIsNone(f["asc_ratio"])
        self.assertIsNone(f["desc_ratio"])
        self.assertIsNone(f["reversal_ratio"])

    def test_two_onsets_ratios_use_all_pairs(self):
        # 区间 [4]：只有 1 对，上行比例 1.0，反转率不可比
        f = F.extract_contour_features([60, REST, 64])
        self.assertEqual(f["interval_count"], 1)
        self.assertAlmostEqual(f["mean_abs_interval"], 4.0)
        self.assertAlmostEqual(f["asc_ratio"], 1.0)
        self.assertAlmostEqual(f["desc_ratio"], 0.0)
        self.assertIsNone(f["reversal_ratio"])

    def test_reversal_after_removing_unison(self):
        # 区间 [0, 4, -4]：同音 1 个；上行/下行比例分母为全部 3 对
        f = F.extract_contour_features([60, 60, 64, 60])
        self.assertEqual(f["interval_count"], 3)
        self.assertEqual(f["unison_count"], 1)
        self.assertEqual(f["nonzero_interval_count"], 2)
        self.assertAlmostEqual(f["mean_abs_interval"], 8.0 / 3.0)
        self.assertAlmostEqual(f["asc_ratio"], 1.0 / 3.0)
        self.assertAlmostEqual(f["desc_ratio"], 1.0 / 3.0)
        self.assertEqual(f["comparable_direction_pairs"], 1)
        self.assertAlmostEqual(f["reversal_ratio"], 1.0)

    def test_no_reversal_when_same_direction(self):
        f = F.extract_contour_features([60, 62, 64])
        self.assertAlmostEqual(f["reversal_ratio"], 0.0)
        self.assertEqual(f["comparable_direction_pairs"], 1)

    def test_rest_and_hold_skipped_but_repeats_count(self):
        # 同音连奏两次起音仍计作两个起音，中间隔着 HOLD
        f = F.extract_contour_features([60, HOLD, 60, REST, 60])
        self.assertEqual(f["onset_count"], 3)
        self.assertEqual(f["unison_count"], 2)
        self.assertAlmostEqual(f["mean_abs_interval"], 0.0)
        self.assertIsNone(f["reversal_ratio"])

    def test_mask_is_skipped(self):
        f = F.extract_contour_features([60, MASK, MASK, 62, MASK])
        self.assertEqual(f["onset_count"], 2)
        self.assertAlmostEqual(f["pitch_range"], 2.0)
        self.assertAlmostEqual(f["mean_abs_interval"], 2.0)

    def test_pitch_range_is_max_minus_min(self):
        f = F.extract_contour_features([72, 60, 67])
        self.assertAlmostEqual(f["pitch_range"], 12.0)

    def test_valid_segment_requires_two_onsets(self):
        self.assertTrue(F.is_valid_segment([60, REST, 64]))
        self.assertFalse(F.is_valid_segment([60, REST, REST]))
        self.assertFalse(F.is_valid_segment([60, MASK, 64]))
        self.assertTrue(F.is_complete([60, REST, 64]))


class TestOrphanHolds(unittest.TestCase):
    """孤立 HOLD 统计与「解释为静音」的清理。"""

    def test_leading_hold_is_orphan(self):
        tokens = [HOLD, 60, HOLD, HOLD]
        self.assertEqual(F.count_orphan_holds(tokens), 1)
        self.assertEqual(F.clean_orphan_holds_to_rest(tokens), [REST, 60, HOLD, HOLD])

    def test_hold_after_rest_is_orphan(self):
        tokens = [60, REST, HOLD]
        self.assertEqual(F.count_orphan_holds(tokens), 1)
        self.assertEqual(F.clean_orphan_holds_to_rest(tokens), [60, REST, REST])

    def test_trailing_hold_after_pitch_is_not_orphan(self):
        tokens = [60, HOLD, HOLD]
        self.assertEqual(F.count_orphan_holds(tokens), 0)
        self.assertEqual(F.clean_orphan_holds_to_rest(tokens), tokens)

    def test_clean_does_not_mutate_input(self):
        tokens = [HOLD, 60]
        before = list(tokens)
        F.clean_orphan_holds_to_rest(tokens)
        self.assertEqual(tokens, before)


class TestTranspositionKey(unittest.TestCase):
    def test_transposed_copies_share_key(self):
        a = [60, 62, REST, 64]
        b = [62, 64, REST, 66]
        self.assertEqual(F.transposition_key(a), F.transposition_key(b))

    def test_rhythm_difference_breaks_key(self):
        a = [60, 62, REST, 64]
        b = [60, 62, 62, 64]
        self.assertNotEqual(F.transposition_key(a), F.transposition_key(b))


class TestAgainstUpstreamB(unittest.TestCase):
    """与 B 的自检实现逐条对齐（B 的代码只读引用，不改动）。"""

    def test_matches_b_self_check_on_fixture_and_real(self):
        from src.model.metrics import extract_contour_features as b_extract

        fixture = REPO_ROOT / "data" / "fixtures" / "fixture-01.jsonl"
        checks = 0
        if fixture.exists():
            for rec in load_run_samples_safe(fixture):
                self._assert_same(F, b_extract, rec["tokens"])
                checks += 1
        manifest = REPO_ROOT / "data" / "manifests" / "tianjin.jsonl"
        if manifest.exists():
            records = load_manifest_records(REPO_ROOT / "data" / "manifests")
            for rec in records[:500]:
                self._assert_same(F, b_extract, rec["tokens"])
                checks += 1
        self.assertGreater(checks, 0)

    def test_orphan_cleaning_matches_b(self):
        from src.model.metrics import clean_orphan_holds_to_rest as b_clean
        from src.model.metrics import count_orphan_holds as b_count

        samples = [
            [HOLD, 60, HOLD],
            [60, REST, HOLD, 62],
            [REST, REST, HOLD, HOLD, 60],
            [60, MASK, HOLD],
            [60, HOLD, 62, REST, HOLD],
        ]
        for tokens in samples:
            self.assertEqual(F.count_orphan_holds(tokens), b_count(tokens))
            self.assertEqual(F.clean_orphan_holds_to_rest(tokens), b_clean(tokens))

    def _assert_same(self, mine, theirs, tokens):
        a, b = mine.extract_contour_features(tokens), theirs(tokens)
        pairs = {
            "pitch_range": "pitch_range",
            "mean_abs_interval": "mean_abs_interval",
            "asc_ratio": "asc_ratio",
            "desc_ratio": "desc_ratio",
            "reversal_ratio": "reversal_ratio",
            "onset_count": "onset_count",
        }
        for mine_key, their_key in pairs.items():
            self.assertEqual(a[mine_key], b[their_key],
                             f"{mine_key} 不一致：C={a[mine_key]} B={b[their_key]} tokens={tokens}")


class TestPairing(unittest.TestCase):
    """配对键与样本数对齐。"""

    def test_fixture_run_pairs_completely(self):
        run_dir = REPO_ROOT / "results" / "m1-fixture-smoke-eval"
        if not (run_dir / "samples.jsonl").exists():
            self.skipTest("缺少 fixture 运行样本")
        rows = load_run_samples(run_dir)
        trials = build_trials(rows)
        self.assertGreater(len(trials), 0)
        # 每个试验的四条记录都齐全，且 original 只按曲目出现一次
        self.assertTrue(all(set(tr.tokens) == {"original", "noised", "reconstructed", "baseline"}
                            for tr in trials))
        self.assertEqual(len(trials), len({tr.noise_id for tr in trials}))
        generated = build_generated(rows)
        self.assertTrue(all(r["variant"] == "generated" for r in generated))

    def test_trial_counts_reconcile_with_records(self):
        run_dir = REPO_ROOT / "results" / "m3-eval-transformer-13vol"
        if not (run_dir / "samples.jsonl").exists():
            self.skipTest("缺少主实验运行样本")
        rows = load_run_samples(run_dir)
        trials = build_trials(rows)
        n_original = sum(1 for r in rows if r["variant"] == "original")
        n_generated = len(build_generated(rows))
        # 每条 original 记录一次；每个 trial 贡献 noised/reconstructed/baseline 三条
        self.assertEqual(len(trials) * 3 + n_original + n_generated, len(rows))
        # 主实验协议：260 曲 × 3 档 × 2 种子
        self.assertEqual(len(trials), 1560)
        self.assertEqual(n_original, 260)
        self.assertEqual(n_generated, 500)


def load_run_samples_safe(path: Path):
    from src.analysis.io import read_jsonl
    return read_jsonl(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
