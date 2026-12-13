# C 特征与统计：旋律轮廓的噪声梯度、模型/基线配对比较与生成核查

| 字段 | 值 |
| --- | --- |
| 日期 | 2026-12-13（北京时间） |
| 类别 | analysis |
| Issue / PR | #5 / PR（创建后补齐） |
| 人类负责人 | `@huluwa3236626` |
| 执行者 | DeepSeek Harness Agent，协助完成角色 C（特征与统计）的指标实现、噪声梯度与配对统计、PCA、生成质量核查、图表与文档整理 |
| 影响路径 | `src/analysis/`、`tests/test_features.py`、`results/c-m3-analysis/`、`results/c-m1-fixture-analysis/`、`docs/analysis.md`、`changelog/2026-12-13-huluwa3236626-issue-5-analysis.md` |

## 变更与影响

- 按 `docs/research-plan.md` §4 与 `docs/interfaces.md` 实现 C 的完整分析链路（`src/analysis/`），**未修改 `docs/interfaces.md`、A 的 `src/data/`、B 的 `src/model/`、`configs/` 及任何上游 `results/<run_id>/` 产物**：
  - `features.py`：主指标（音域、平均绝对音程、上/下行比例、方向反转比例）的**独立实现**，含孤立 `HOLD` 清理、有效片段判定、完全/移调等价重复键；
  - `io.py`：以上游 `noise_id` 为键还原配对试验表，缺任一角色即抛错（不静默丢样本）；
  - `aggregate.py`：逐样本特征表、按曲汇总（先消掉种子伪重复）、噪声梯度、模型/基线配对比较、百分位 bootstrap；
  - `pca_analysis.py`：在**真实训练片段**上判定零方差列并拟合标准化与 PCA，再用同一变换投影留出/重建/生成；
  - `quality.py`：生成有效率、孤立延音、批内与对训练集的重复率、各输出变体的 `MASK` 残留与可解码率；
  - `figures.py` + `run_analysis.py`：7 张统计图与直接可执行入口（`--figures-only` 可从表重画全部图）；
  - `verify_upstream.py`：把 C 的独立实现与 B 的 `metrics_summary.json` 逐字段比对。
- 产出 `results/c-m3-analysis/`：逐样本特征表（5,440 行）、按曲汇总（1,560 行）、三运行各自的噪声梯度与配对比较表、PCA 得分/载荷/汇总、生成质量与重建契约 JSON、7 张图、索引 `README.md` 与运行凭据 `analysis_manifest.json`。
- 同时产出 `results/c-m1-fixture-analysis/` 作为 M1 合成联调的小跑证据（`data_kind: fixture`），与正式实验分目录、不混用。
- 新增 `tests/test_features.py`（19 项）：固定主指标定义、孤立 `HOLD` 规则、移调等价键、配对计数可对账，并在 fixture 与 500 条真实样本上与 B 的实现逐条等价。
- 报告章节 `docs/analysis.md` 给出方法、噪声梯度、配对检验、PCA、生成质量、机理解释与 8 条局限，可作为最终报告统计部分底稿。

## 验证与证据

环境：仓库内 `.venv`（Python 3.12.14），numpy 2.5.5 / pandas 3.1.2 / scipy 1.18.1 / scikit-learn 1.10.0 / matplotlib 3.11.2。输入为 A 的数据 `v261103`（13 卷 33,488 片段）与 B 的三个 `m3-eval-*` 运行（PR #4，commit `3bdb6d5a`）。

| 检查 | 状态 | 命令或复核方法 | 输入版本与结果/证据 |
| --- | --- | --- | --- |
| 特征定义与配对口径单测 | 通过 | `python -m unittest tests.test_features -v` | 19/19 通过（0.5s）：主指标逐条固定、孤立 `HOLD` 清理与 B 等价、配对计数可对账（1,560 试验 = 260 + 1,560×3 + 500） |
| M1 `fixture` 联调小跑 | 通过 | `run_analysis --run-dir results/m1-fixture-smoke-eval --manifest-dir data/fixtures/fixture-01.jsonl --data-kind fixture` | `data_kind: fixture`，72 记录 / 18 试验 / 1 曲，表与图全部生成 |
| **与 B 自检数值交叉核对** | 通过 | `python -m src.analysis.verify_upstream --run-dir ...×3` | **441 项（147×3 运行）零不一致**（容差 1e-4）：记录数、原曲轮廓、三档掩码率下模型与基线的按曲 MAE（`n_songs`/`mean_mae`/`median_mae`）、孤立延音、生成质量全部字段 |
| C 落盘表与重算一致 | 通过 | 同上（`verify_vs_upstream.json` 的 `table_checks`） | 三运行的 `noise_gradient_*.csv` 与重算 `mean` 最大绝对差 ≤1e-9 |
| 配对前提独立复核 | 通过 | 直接比对三份 `samples.jsonl` | 1,560 个 `noise_id` 全部可回连；conv1d/cond 相对主运行的掩码模式 **1,560/1,560 逐位相同**；260 首 original 完全一致；重建在可见位置改动 0 次；重建/基线/生成 `MASK` 残留 0 |
| 正式噪声梯度实验 | 通过 | `run_analysis --run-dir ...×3 --manifest-dir data/manifests --data-kind real` | `data_kind: real`：260 曲 / 1,560 配对试验 / 500 生成。音域 MAE `1.06/2.14/3.35`（基线 `5.20/7.01/8.26`），平均音程 MAE `0.37/0.59/0.75`（基线 `1.71/2.78/3.56`）；15 个配对单元中 **12 个 p<0.05**，方向类指标在高噪声档不显著（下行比例 0.75 档 p=0.682） |
| PCA | 通过 | 同上 + `pca_summary.json` | 训练集 26,789 条（完整个案 26,208，剔除 581）、零方差列 0 个；PC1 `35.0%`（音域/音程幅度轴）、PC2 `28.7%`（走向与转折轴），累计 `63.7%`；各组剔除数与有效片段数逐组记录 |
| 生成质量核查 | 通过 | 同上 + `generated_quality.json` | 完整采样 `100%`、可解码 `100%`、有效片段 `99.6%`（498/500）、批内完全/移调重复 `0.0%`、对训练集 `0.2%`/`0.6%`、孤立延音 `1.6%` |
| 图表可从指定输入重生成 | 通过 | `run_analysis --figures-only` | 仅读 `results/c-m3-analysis/` 的表与上游 `samples.jsonl`，重画 **7/7** 张图 |
| 上游产物未被修改 | 通过 | 与下载 tarball 对拍 | `upstream/` 与 `work/` 中他人文件逐字节一致；C 的全部改动限于 `src/analysis/`、`tests/test_features.py`、`results/c-*/`、`docs/analysis.md` 与本片段 |

## 交接

- **D（乐谱、音频与报告）**：
  - 图与表入口见 `results/c-m3-analysis/README.md`；`fig1`–`fig5` 可直接进报告，`fig6`/`fig7` 是较好/失败案例的音高轨迹（样本 `tianjin:350:w0`、`jilin:655:w0`、`jiangsu1:397:w0` / `jilin:685:w0`），可与 D 自己的谱例对照使用。
  - 图注需注明统计单元为曲目（260 首）、误差为 95% bootstrap CI、分档为目标掩码率。
  - 提案给报告的三个关键数字：音域 MAE 三档 1.06/2.14/3.35（基线 5.20/7.01/8.26）；模型更优曲目比例 84%/87%/89%；孤立延音 0.83% vs 基线 48.1%。
- **B（条件与基线复核）**：
  - `verify_vs_upstream.json` 为 441 项零不一致的逐字段凭据；`reconstruction_contract.json` 给出各变体 `MASK` 残留/可解码/孤立延音。
  - `configs/m3_eval_protocol.json` 复核结论见 `docs/analysis.md` §4.1：协议可用，建议随结论声明「首个窗口确定性选择、每曲仅 2 种子、档内实际掩码率波动（0.25 档实为 0.063–0.500）」三项限制；`smoothing = 0` 的基线自带位置条件支撑截断，评价其优势时需说明。
  - 方向类指标（上行/下行/反转比例）在高噪声档不显著，建议 `docs/model.md` 的表述区分「幅度类」与「方向类」轮廓维度，避免以单一 MAE 概括。
- **A（数据与编码）**：
  - 已按接口把孤立 `HOLD` 在特征提取时解释为静音，原始序列不改动；13 卷 `tonic` 缺失 119 条（0.36%）、260 首留出曲中 2 首缺失，本模块未做按调式分层，若后续要按调式分析需先定缺失处理口径。
- **待办及限制**：
  - 每曲仅 1 个窗口，无法评估曲内多片段一致性；建议后续按 `group_id` 做簇级聚合。
  - 未做多重比较校正；未对每片段起音对数设下限（敏感性分析待补）。
  - 未做端到端单样本手工复算（只到汇总级与单测级）；听感与谱面结论以 D 的导出为准。
  - PR 创建后需补齐 Issue/PR 编号与人类负责人账号，并请 B 复核条件与基线、D 用清单复画一张图。
