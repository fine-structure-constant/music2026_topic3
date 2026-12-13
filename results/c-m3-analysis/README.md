# C 特征与统计 · 结果索引（`results/c-m3-analysis/`）

本目录归档角色 **C** 的正式分析产物：逐样本特征表、按曲汇总、噪声梯度、模型/基线配对比较、PCA、生成质量核查与统计图。方法与解释见 [`docs/analysis.md`](../../docs/analysis.md)。

- 输入代码基线：A 的数据 `v261103` + B 的 `m3-eval-*` 三个运行（PR #4，commit `3bdb6d5a`）。
- 输入文件的 SHA-256 与运行命令全部记录在 [`analysis_manifest.json`](analysis_manifest.json)。
- 本目录只读上游 `data/manifests/` 与 `results/<B 的 run_id>/`，**不修改任何他人产物**。

---

## 给 D（报告与图表）

| 用途 | 文件 |
| --- | --- |
| 噪声梯度重建曲线 | `figures/fig1_noise_gradient.png` ← `noise_gradient_all_runs.csv` |
| 模型 vs 基线配对差 | `figures/fig2_paired_diff.png` ← `paired_comparison_all_runs.csv` |
| PCA 散点 / 载荷 | `figures/fig3_pca_scatter.png`、`figures/fig4_pca_loadings.png` ← `pca_scores.csv`、`pca_loadings.csv` |
| 原量纲特征分布 | `figures/fig5_feature_distributions.png` ← `features_per_sample.csv` |
| 典型较好/失败案例轨迹 | `figures/fig6_contour_examples_good.png`、`figures/fig7_contour_examples_fail.png` |

图注建议注明：统计单元为**曲目**（260 首），误差为 95% bootstrap CI，目标掩码率 0.25/0.50/0.75。
案例图用的样本 ID：较好 `tianjin:350:w0`、`jilin:655:w0`、`jiangsu1:397:w0`；失败 `jilin:685:w0`。
七张图全部可由 `--figures-only` 从本目录的表重生成，不需要重算统计。

## 给 B（条件与基线复核）

- `verify_vs_upstream.json`：C 独立实现与 B 的 `metrics_summary.json` 逐字段比对，**441 项零不一致**（三个运行各 147 项）。
- `reconstruction_contract.json`：各输出变体的 `MASK` 残留、可解码率、孤立 `HOLD` 统计。注意 `noised` 组标为 `metrics_applicable: false`（其孤立延音是掩码造成的假象）。
- `paired_comparison_*.csv`：每档掩码率下模型与基线的配对差、CI、模型更优比例与 Wilcoxon p。

## 文件清单

| 文件 | 行数/张数 | 说明 |
| --- | ---: | --- |
| `features_per_sample.csv` | 5,440 | 逐样本特征（original 260 + noised/reconstructed/baseline 各 1,560 + generated 500） |
| `features_by_song.csv` | 1,560 | 按 (曲目, 掩码率, 方法) 汇总，种子已平均 |
| `features_by_trial_<run_id>.csv` | 1,560 ×3 | 每个 `noise_id` 一行，含原曲/预测特征与偏差 |
| `noise_gradient_<run_id>.csv` | 30 ×3 | 方法 × 掩码率 × 特征的整体统计 |
| `paired_comparison_<run_id>.csv` | 15 ×3 | 掩码率 × 特征的配对比较与检验 |
| `noise_gradient_all_runs.csv` | 90 | 三运行合并（含 `run_id`） |
| `paired_comparison_all_runs.csv` | 45 | 三运行合并 |
| `real_baseline_features.csv` | 15 | 训练/验证/测试真曲的特征分布基准 |
| `pca_scores.csv` | 8,272 | 各组片段在 PC1–PC5 上的得分 |
| `pca_loadings.csv` | 25 | 特征 × 主成分载荷 |
| `pca_summary.json` | 1 | 拟合口径、解释方差、剔除数与各组有效片段数 |
| `generated_quality.json` | 1 | 生成质量与重复核查 |
| `reconstruction_contract.json` | 1 | 重建/基线/生成的完整性契约 |
| `verify_vs_upstream.json` | 1 | 与 B 自检的逐字段比对 |
| `analysis_manifest.json` | 1 | 运行凭据（时间、命令、依赖、输入哈希、输出清单） |
| `figures/*.png` | 7 | 统计图 |

## 口径提醒

- CSV 为 `utf-8-sig`（Windows 版 Excel 可直接打开中文列名）；JSON/JSONL 为 UTF-8。
- 缺失值在 CSV 中为空单元格，在 JSON 中为 `null`，**不写 0**；各项的「有效曲目数」见 `n_songs` / `n_*` 列。
- `pitch_range` 与 `mean_abs_interval` 单位为半音，三个比例类指标为 0–1 的无量纲值。
- `features_per_sample.csv` 中 `original` 每个 `source_sample_id` 只出现一次（原曲不随种子重复），其余变体按 1,560 组试验展开。
