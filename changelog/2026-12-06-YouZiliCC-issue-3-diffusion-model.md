# B 扩散模型与采样：离散吸收式掩码扩散全流程实现与 M1–M3 实验交付

| 字段 | 值 |
| --- | --- |
| 日期 | 2026-12-06（北京时间） |
| 类别 | model |
| Issue / PR | #3 / PR（创建后补齐） |
| 人类负责人 | @YouZiliCC |
| 执行者 | Antigravity Agent，协助完成角色 B（扩散模型与采样）的架构设计、代码实现、单测验证、GPU 全量训练/采样及文档整理 |
| 影响路径 | `src/model/`、`configs/`、`tests/test_diffusion_contract.py`、`results/`、`docs/model.md`、`changelog/2026-12-06-YouZiliCC-issue-3-diffusion-model.md` |

## 变更与影响

- 按 `docs/research-plan.md` 与 `docs/interfaces.md` 实现完整的离散吸收式掩码扩散训练、配对带噪重建（含位置频次基线）及纯噪声自由生成管线：
  - 严格沿用 A 的词表（`0..127` 起音 / `128` REST / `129` HOLD / `130` MASK）与定长 32 格接口，**未修改 `docs/interfaces.md`**；
  - 经对 13 卷全量 33,488 片段核查，确认上游 MusicXML 为首调唱名记谱（实际仅 31 种 token，`HOLD` 占 52.7%，跨调号共享同一组 C 大调五声音级），**正式确认接受 A Issue #1「不做 tonic 移调」决策**。
- 在统一接口下实现两套去噪网络骨干与独立频次基线：
  - `Conv1DDenoiser`（2.49M，残差膨胀 1D CNN + FiLM 时间步调制，对齐纲领首版）；
  - `TransformerDenoiser`（7.41M，6 层 DiT 风格 AdaLN-Zero 双向 Transformer，主力架构；原生支持可选 11 省市 `region` + `meter` 条件与 CFG）；
  - `PositionalFrequencyBaseline`（仅基于训练集估计 32 个网格位置经验频率，与扩散模型严格共享 `noise_id` 实际掩码）。
- 完成 M1 合成联调、M2/M3 13 卷全量训练与 260 留出曲配对评估（三套 13 卷模型共享同一 1,560 份带噪输入 + 500/550 条自由生成），以及陕西/广东两省的「单卷从头训练 vs 13 卷通用预训练 vs 预训练+单卷 SFT」对照实验与 96 格滑窗长曲续写演示；19 次归档运行全部执行于干净代码提交 `0012828`（`git.dirty = false`）。
- 大体量模型权重保留在本地忽略目录 `runs/<run_id>/`，轻量化实验凭据（`run.json`）、训练曲线、诊断统计与三份主力评估 `samples.jsonl` 归档于 `results/`（合计约 6.9 MB），C/D 检出后可直接消费。

## 验证与证据

所有检查均在 `Python 3.12.3`、`PyTorch 2.14.1+cu130`、`NVIDIA GB10` 环境执行，数据集版本 `v261103`（13 卷，33,488 片段）。

| 检查 | 状态 | 命令或复核方法 | 输入版本与结果/证据 |
| --- | --- | --- | --- |
| 核心契约与边界单测 | 通过 | `python -m unittest discover -s tests -v` | 8/8 通过（1.32s）：覆盖 $t=0/T$ 边界、单调吸收、闭式与逐步边际一致、可见位保持、零 `MASK`、批量/单条 `sample_seeds` 逐位一致、基线不变量、13 卷零 group 泄漏 |
| M1 `fixture` 过拟合与联调 | 通过 | `train.py` (`fixture_smoke_train.json`) + `sample.py` (`fixture_smoke_eval.json`) | `data_kind: fixture`（`m1-fixture-smoke-train` / `m1-fixture-smoke-eval`）：`val_loss = 0.2436`；0.25/0.50 掩码重建准确率 `100.0%`（基线 `43.8%/47.7%`）；72 条记录通过 `validate_samples_records` 硬校验 |
| M2/M3 13 卷全量训练 | 通过 | `train.py`（`m2_conv1d_13vol.json`、`m2_transformer_13vol.json`、`m3_cond_transformer_13vol.json`） | `data_kind: real`（26,789 / 3,348）：1D CNN `val_loss=1.2531`（`a9fb796fb0cf`）；DiT Transformer `val_loss=1.2557`（`df208c9b7a8c`）；条件 Transformer `val_loss=1.2489`（`3968a4cae43e`） |
| M3 配对重建与自由生成 | 通过 | `sample.py`（`m3_eval_protocol.json`、`m3_eval_cond_protocol.json`，共享 `noise_id`） | `results/m3-eval-transformer-13vol/samples.jsonl`（5,440 行，`d7d3506c3a9c`）：0.25/0.50/0.75 掩码准确率 `59.2%/54.2%/48.2%`（基线 `38.6%/38.7%/37.9%`），音域 MAE `1.06/2.14/3.35`（基线 `5.20/7.01/8.26`）；500 生成有效率 `99.6%`、可解码率 `100%`、未见 token `0`、对训练集全同重复 `0.2%` |
| 单卷 SFT 对照实验 | 通过 | `train.py`（`--init-from`）+ `sample.py`（陕西 151 留出段、广东 259 留出段） | 陕西 SFT `val_loss 1.4095→1.3109`（0.25/0.50/0.75 准确率均最高，生成音域 `10.55→11.33` 逼近真曲 `11.78`）；广东 SFT `val_loss 1.2433→1.2045`（生成音域 `10.55→9.63` 逼近真曲 `8.64`），两省孤立 `HOLD` 均较从头训下降 5–10 倍 |
| 全部 19 份 `run.json` 凭据审计 | 通过 | 脚本全量核验 `results/*/run.json` | 19/19 均为 `commit=0012828d878076d5fbdabe06aa21d439d7edbb8c`、`branch=cc/YouZiliCC/3-diffusion-model`、`dirty=false`、`status=completed` |

## 交接

- **C（特征与统计）**：
  - 首选主实验输入：`results/m3-eval-transformer-13vol/samples.jsonl`（260 留出曲 × 3 档 × 2 种子 + 500 自由生成，含 `original`/`noised`/`reconstructed`/`baseline`/`generated` 与完整配对键）；
  - 架构与条件对照输入：`results/m3-eval-conv1d-13vol/samples.jsonl` 与 `results/m3-eval-cond-transformer-13vol/samples.jsonl`（三者共享同一批 1,560 份带噪输入与 `noise_id`，可直接做严格配对检验）；
  - 评估协议配置文件：`configs/m3_eval_protocol.json`，请 C 复核样本筛选与种子策略；若需增补全量 3,351 测试片段评估，可用本仓库脚本直接重跑。
- **D（乐谱、音频与报告）**：
  - 可直接消费上述 `samples.jsonl`，并参考 `docs/model.md` §7 中按明确规则筛选的较好案例（`tianjin:350:w0` / `jilin:655:w0` / `jiangsu1:397:w0`）与失败案例（`jilin:685:w0`）制作对照谱与音频；
  - 附加展示材料：`results/m3-eval-cond-transformer-13vol/cross_region_cases.jsonl`（跨地域风格补全）与 `results/m3-demo-long-melodies/long_melodies.jsonl`（5 条 96 格滑窗续写旋律）；
  - **解码提醒**：本交付保留模型原始输出（含极少量孤立 `HOLD`，约 `0.4%–2.2%`）；调用 `src/data/codec.from_grid()` 渲染前请按 `docs/interfaces.md` 约定将孤立 `HOLD` 解释为 `REST`（可复用 `src/model/metrics.clean_orphan_holds_to_rest()`）。
- **A（数据与编码）**：请复核词表范围（所有生成与重建 0 训练外 token、0 `MASK`）、划分仅用 `train`/`val`/`test` 无越界，以及 `docs/model.md` §1 对「不做移调」决策的确认说明。
- **待办及限制**：
  - 权重文件（`.pt`）存于本地忽略目录 `runs/`，若组员需直接拉取权重而非本地重跑（单次完整 13 卷训练在 GPU 上约 3.5–6.5 分钟），可按 `run.json` 中记录的 sha256 另行通过网盘共享；
  - `m3-eval-shaanxi1-*` 与 `m3-eval-guangdong-*` 6 次单卷 SFT 对照仅归档了 `run.json` 与 `metrics_summary.json`（未重复提交约 4 MB 的原始 `samples.jsonl`），如 C/D 需要可按对应 `run.json` 命令 2 秒复现。
