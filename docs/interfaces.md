# 数据与实验交接

以下为 M1 的初始接口。A 与 B、C、D 确认后冻结为首版。共享字段、编码、采样语义及输出位置的变更，在同一 PR 更新此页、样例和受影响的读写端。

## 目录与责任

| 路径 | 内容 | 主责 |
| --- | --- | --- |
| `src/data/` | 解析、清洗、量化、编码和解码 | A |
| `data/manifests/`、`data/fixtures/` | 可提交的来源与划分清单、合成联调样本 | A |
| `src/model/`、`configs/` | 扩散模型、训练采样入口和配置 | B（实验配置与 C 共审） |
| `src/analysis/` | 特征、配对比较、PCA 和统计图生成 | C |
| `src/render/`、`report/` | 乐谱与音频渲染、报告源文件和引用的附件 | D |
| `runs/<run_id>/` | 本地运行产物，包括完整生成结果、日志和权重 | 运行者 |
| `results/<run_id>/` | 归档运行清单、轻量结果表和报告引用索引 | B/C 产出，D 汇总 |

各模块实现时在仓库补充其可直接执行的入口及依赖版本。脚本接收相对路径或显式参数。团队以 M1 往返用例和 M2 小跑作为最小共同验证入口。

## A 到 B/C/D · 片段与编码

- 初始网格为每四分音符 4 格，建议选同一稳定拍号（如 2/4 或 4/4），取小节对齐、长度为 8 个四分音符的窗口，共 32 格。遇到窗口左边界跨音先跳过该窗口，右边界超出的音在窗口尾截断。记录量化容差和截断规则，汇报剔除数量。
- 每格一个整数。MIDI 音高 `0..127` 表示起音，`128` 是 `REST`，`129` 是 `HOLD`，`130` 是模型使用的 `MASK`。固定长度首版无需填充符。连续两格相同音高 token 表示同音连奏的两次起音。`HOLD` 延长当前发声音高。`REST` 结束当前音符。
- 干净序列保存为 UTF-8 JSONL，每行字段至少含 `sample_id`、`song_id`、`group_id`、`dataset_version`、`split`（`train`/`val`/`test`）、`start_step`（量化后的原曲起始格，零起点）、`steps_per_beat`（每四分音符的格数）、`meter`（如 `"2/4"`）和 `tokens`。真实样本经清单中的 `song_id` 关联上游 ID、来源和原始文件。相同 `group_id` 的整曲、切片及已识别的异体共用一个划分。
- 最小交付包含带休止、延音及连续同音起音的合成样本，能展示编码、解码及再次编码的一致性。真实数据交付附记录数、各划分曲目/片段数、剔除原因、来源版本与文件校验值。

以下是教学用的 8 格缩短样例，用于说明字段。首版正式片段使用 32 格。

```json
{"sample_id":"fixture-01","song_id":"fixture-song-01","group_id":"fixture-group-01","dataset_version":"fixture-v1","split":"train","start_step":0,"steps_per_beat":4,"meter":"2/4","tokens":[60,60,129,128,62,129,129,128]}
```

## B 到 C/D · 一次运行的样本

用 UTF-8 JSONL 记录样本，每条至少包含 `run_id`、`output_id`、`variant`、`tokens`。`output_id` 在同一次运行内唯一。类别取 `original`、`noised`、`reconstructed`、`baseline`、`generated`。原曲可通过 `source_sample_id` 直接引用原样本清单，联调时也可随运行保存显式 `original` 记录。

| 适用记录 | 补充字段 |
| --- | --- |
| `original` | `source_sample_id` |
| `noised`、`reconstructed`、`baseline` | `source_sample_id`、`noise_id`、`t`、`target_mask_rate`、`actual_mask_rate`。同一次前向加噪的三类记录共用 `noise_id`。带噪记录保存 `noise_seed`，重建和基线保存各自的 `sample_seed` |
| `generated` | `sample_seed`、`source_sample_id: null`，长度和拍号从运行配置读取 |

保留原始输出。对起始或静音后的孤立 `HOLD`，统一报告次数，并在渲染和特征提取时解释为静音。带噪预览把 `MASK` 作为独立类别标记，播放时用静音预览，同一规则下紧跟其后的孤立 `HOLD` 也保持静音。其余输出的 `MASK` 属于未完成采样，应记录失败。报告中引用任何后处理样例时注明规则及无效样本数。

## B/C/D 到报告 · 实验凭据

每次拟引用的运行保留一个 `run.json` 或等价清单，记录运行 ID、时间、代码 commit、数据/编码版本、划分清单、完整配置与实际执行命令、各种子、软件版本、运行状态及输出路径。训练或采样涉及权重时记录 checkpoint 标识和校验值。联调运行写 `data_kind: fixture`，真实数据运行写 `data_kind: real`。提交实验结果时注明运行代码的 commit；如在工作区有改动，归档可复现的补丁或用提交后的代码补跑。

C 将特征表按 `run_id`、`output_id` 回连样本，重建统计可回连 `source_sample_id`、`noise_id`。D 报告中的图、表、乐谱和音频附题注或索引，能定位到运行 ID、筛选规则和样本 ID。正式附件使用 MusicXML 或 MIDI 存谱，附可阅读的谱图及可直接播放的音频。未执行或失败的运行按实际状态记载。
