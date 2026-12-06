# B 扩散模型与采样 · 归档结果索引（`results/`）

本目录归档角色 **B（`@YouZiliCC`）** 全部可引用的实验凭据（`run.json`）、训练曲线（`train_log.jsonl`）、诊断汇总（`metrics_summary.json`）及交付下游 C/D 直接读取的标准样本清单（`samples.jsonl`）。

- 所有运行均基于同一干净代码提交 `0012828d878076d5fbdabe06aa21d439d7edbb8c`（`git.dirty = false`）与 A 交付的数据版本 `v261103`（13 卷，33,488 片段，零 `group_id` 跨划分泄漏）。
- 大体量模型权重（`.pt`）与完整中间运行目录存放在本地忽略目录 `runs/<run_id>/`，其 SHA-256 校验值与复跑命令均完整记录在各 `run.json` 中。

---

## C / D 首选直接消费入口

| 用途 | 目录与主文件 | 说明 |
| --- | --- | --- |
| **M1 联调样例 (`fixture`)** | `results/m1-fixture-smoke-eval/samples.jsonl` | 6 条合成样本 × 3 档掩码 + 12 条生成，共 72 行 |
| **M3 主力无条件模型（推荐主实验）** | `results/m3-eval-transformer-13vol/samples.jsonl` | 13 卷 DiT 双向 Transformer：260 留出曲 × 3 档 × 2 种子（1,560 配对重建 + 基线）+ 500 自由生成，共 5,440 行 |
| **M3 架构对照（1D CNN）** | `results/m3-eval-conv1d-13vol/samples.jsonl` | 13 卷残差膨胀 1D CNN，与主力 Transformer **共享完全相同的 1,560 份带噪输入与 `noise_id`**，共 5,440 行 |
| **M3 地域+拍号条件 CFG 扩展** | `results/m3-eval-cond-transformer-13vol/samples.jsonl` | 11 省市地域 + 拍号条件 CFG=1.5，共享同一批 1,560 带噪输入 + 550 均衡分省生成；另附 `cross_region_cases.jsonl`（6 组同输入跨地域风格补全） |
| **11 省市嵌入相似度矩阵** | `results/m3-cond-transformer-13vol/region_embedding_similarity.json` | 条件 Transformer 自动学得的 11 省市余弦相似度与最近邻 |
| **滑窗长曲续写展示（附加彩蛋）** | `results/m3-demo-long-melodies/long_melodies.jsonl` | 5 条 96 格（24 拍 / 2/4 拍 12 小节）零孤立 `HOLD` 长旋律，供 D 渲染音频附件 |

---

## 全部 19 次归档运行一览

### 1. 训练运行（8 次）

| `run_id` | `data_kind` | 架构与范围 | 参数量 | 最佳轮 / 总轮 | 最佳 `val_loss` | `val_mask_acc` | `best.pt` sha256 前 12 位 |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| `m1-fixture-smoke-train` | `fixture` | Transformer (6 条联调) | 994,178 | 500 / 500 | 0.2436 | 0.9000 | `3573deeb705d` |
| `m2-conv1d-13vol` | `real` | ResConv1D (13 卷全量) | 2,490,178 | 70 / 80 | 1.2531 | 0.6074 | `a9fb796fb0cf` |
| `m2-transformer-13vol` | `real` | DiT Transformer (13 卷全量) | 7,406,466 | 100 / 100 | 1.2557 | 0.6081 | `df208c9b7a8c` |
| `m3-cond-transformer-13vol` | `real` | 条件 DiT Transformer (13 卷) | 7,410,306 | 86 / 100 | **1.2489** | 0.6072 | `3968a4cae43e` |
| `m3-scratch-shaanxi1` | `real` | Transformer 陕西从头训 | 7,406,466 | 84 / 120 | 1.4095 | 0.5861 | `b196e236686a` |
| `m3-sft-shaanxi1` | `real` | 13 卷预训练 → 陕西 SFT | 7,406,466 | 3 / 30 | **1.3109** | 0.6011 | `d27d12b5a927` |
| `m3-scratch-guangdong` | `real` | Transformer 广东从头训 | 7,406,466 | 120 / 120 | 1.2433 | 0.5868 | `5b65bd5fb45e` |
| `m3-sft-guangdong` | `real` | 13 卷预训练 → 广东 SFT | 7,406,466 | 19 / 30 | **1.2045** | 0.5962 | `3fa08288e447` |

### 2. 采样评估与演示运行（11 次）

| `run_id` | 关联权重 | 评估范围 | 记录数 | `samples.jsonl` 是否入库 |
| --- | --- | --- | ---: | --- |
| `m1-fixture-smoke-eval` | `3573deeb705d` | 6 条 fixture × 3 档 + 12 生成 | 72 | 是 |
| `m3-eval-transformer-13vol` | `df208c9b7a8c` | 260 留出曲 × 3 档 × 2 种子 + 500 生成 | 5,440 | 是（基准带噪集） |
| `m3-eval-conv1d-13vol` | `a9fb796fb0cf` | 复用同 1,560 带噪输入 + 500 生成 | 5,440 | 是 |
| `m3-eval-cond-transformer-13vol` | `3968a4cae43e` | 复用同 1,560 带噪输入(CFG=1.5) + 550 分省生成 | 5,490 | 是（含 `cross_region_cases.jsonl`） |
| `m3-eval-shaanxi1-scratch` | `b196e236686a` | 陕西全部留出 test（151 段）× 3 档 + 150 生成 | 1,660 | 仅归档汇总（完整样本在 `runs/`） |
| `m3-eval-shaanxi1-pretrained` | `df208c9b7a8c` | 陕西全部留出 test（同带噪输入）+ 150 生成 | 1,660 | 仅归档汇总 |
| `m3-eval-shaanxi1-sft` | `d27d12b5a927` | 陕西全部留出 test（同带噪输入）+ 150 生成 | 1,660 | 仅归档汇总 |
| `m3-eval-guangdong-scratch` | `5b65bd5fb45e` | 广东全部留出 test（259 段）× 3 档 + 150 生成 | 2,740 | 仅归档汇总 |
| `m3-eval-guangdong-pretrained` | `df208c9b7a8c` | 广东全部留出 test（同带噪输入）+ 150 生成 | 2,740 | 仅归档汇总 |
| `m3-eval-guangdong-sft` | `3fa08288e447` | 广东全部留出 test（同带噪输入）+ 150 生成 | 2,740 | 仅归档汇总 |
| `m3-demo-long-melodies` | `3968a4cae43e` | 5 条 96 格滑窗续写旋律 | 5 | 是（`long_melodies.jsonl`） |
