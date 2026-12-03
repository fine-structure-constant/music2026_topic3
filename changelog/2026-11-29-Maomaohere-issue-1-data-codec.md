# A 数据与编码：32 格旋律网格编解码与片段清单

| 字段 | 值 |
| --- | --- |
| 日期 | 2026-11-29（北京时间） |
| 类别 | data |
| Issue / PR | #1 / PR（创建后补齐） |
| 人类负责人 | @Maomaohere |
| 执行者 | Agent A（数据与编码），协助实现、验证与记录 |
| 影响路径 | `src/data/codec.py`、`src/data/build_all_volumes.py`、`src/data/build_from_musicxml.py`、`src/data/checks_volumes.py`、`src/data/make_fixture.py`、`data/manifests/`（`datasets.json` + 三卷 JSONL + `splits/`）、`data/fixtures/fixture-01.jsonl`、`docs/codec.md` |

## 变更与影响

- 按 `docs/interfaces.md` 实现旋律编解码：`steps_per_beat=4`、窗口 32 格、按小节对齐；
  token 用 `0..127` 起音 / `128` REST / `129` HOLD / `130` MASK，**未引入接口外的新 token 值**。
- **数据源改为原始 MusicXML**（不再依赖上游纯文本导出）。两条路径的 `tokens` 完全一致
  （四川 2,703 片段逐条相同），已验证。
- **按卷分文件交付**：13 卷各自独立清单，共 **9,740 首 MusicXML → 7,512 曲 → 33,488 片段**。
  训练时可只取需要的卷，不必过滤；也可直接拼接做全量训练集。
- **划分由本流程自切**：按 `group_id` 8:1:1，种子 `20261130` 固定可复现。
  实测 train/val/test = 80.0%/10.0%/10.0%，跨 split 的 group **0**。
- **跨卷同名曲合并分组**：437 组同名曲统一为 `crossvol:<曲名>`，保证不跨卷泄漏。
- **拍号策略**：以上游元数据为准，`null` 不回退到 MusicXML 声明值
  （XML `<time>` 声明 4/4 但 62.7% 小节实为 2/4，不可信）。
- 先拼接整曲再切窗：上游按事件数拆行、不按小节，逐行切窗会使后续窗口起点脱离小节线。
  `start_step` 为**全曲绝对坐标**，可用 `start_step // bar_steps` 定位小节。
- **不做 tonic 移调**（首版决策）：唱名 token 直接映射到 MIDI 36..95。
  代价见 `docs/codec.md` §5：`1=G` 与 `1=C` 同一旋律得到不同 token，模型需自学移调。
- 影响下游：B 读 `data/manifests/<卷>.jsonl` 的 `tokens`；C 用 `song_id`/`group_id` 回连；
  D 用 `tonic`/`meter`/`start_step` 定位原谱。**旧版单卷 `songs.jsonl`、`splits.json` 已删除**，
  改用 `datasets.json` 作总索引。

### 数据扩充说明（重要）

从 3 卷扩充到 13 卷后，**已有三卷的 `tokens` 完全未变，但 `split` 重新分配了**：

| 卷 | 片段数 | tokens 是否变化 | split 变动片段数 |
|---|---:|---|---:|
| sichuan1 | 2,703 | 全同 | 924 |
| hainan | 2,923 | 全同 | 959 |
| shaanxi1 | 1,544 | 全同 | 496 |

原因：切分基于**全局** `group_id` 集合按种子洗牌，集合变了，分配就变。
**若 B 已用旧清单开始训练，结果与当前清单不可比，需重新生成数据或重新训练。**

## 验证与证据

复跑命令：

```powershell
# 构建（三卷）
python src/data/build_all_volumes.py `
  --xml-root "<lyrics-included>" `
  --meta-dir "<metadata/curated>" `
  --out data/manifests

# 验收（三卷 + 全局划分 + MusicXML 全量对照）
python src/data/checks_volumes.py `
  --manifests data/manifests `
  --xml-root "<lyrics-included>"
```

| 检查 | 状态 | 命令或复核方法 | 结果/证据 |
| --- | --- | --- | --- |
| 逐卷接口字面要求 | 通过 | `checks_volumes.py` | 13 卷全部通过：字段齐全、`steps_per_beat`=4、窗口恒 32、拍号仅 2/4 与 4/4、token 全在 0..130 且无 MASK/PAD、`sample_id` 唯一、首格无 HOLD、无孤立 HOLD |
| 逐卷编码解码往返 | 通过 | `checks_volumes.py` | **33,488 / 33,488** 逐位置相同 |
| 逐卷与 MusicXML 逐格对照 | 通过 | `checks_volumes.py`，独立解析 MusicXML 并正确合并 tie | 13 卷全部一致，**7,512 / 7,512 曲** |
| 全局划分无泄漏 | 通过 | `checks_volumes.py` | **6,845** 个 group，跨 split 的 group **0**。train 5,451 组/26,789 片段（80.0%）、val 693 组/3,348（10.0%）、test 701 组/3,351（10.0%） |
| 跨卷同名组同 split | 通过 | `checks_volumes.py` | **437 组**同名曲**全部落在同一 split** |
| 真实小节线对齐率 | 已测量 | `checks_volumes.py` | beijing 51.0%、guangdong 64.5%、hainan 69.6%、hebei1 59.0%、hebei2 66.6%、henan 54.5%、jiangsu1 63.6%、jiangsu2 67.7%、jilin 68.1%、shaanxi1 77.5%、shanghai 56.8%、sichuan1 45.1%、tianjin 50.5%。`start_step % bar_steps == 0` 由构造恒真，不作为证据 |
| 筛选前后计数 | 通过 | `datasets.json` 的 `volumes.*.stats` | 9,740 首 MusicXML → 7,512 曲 / 33,488 片段。剔除原因按拍号分类逐卷记录 |
| 数据源双路互证 | 通过 | `_analysis/` 历史记录 | 上游纯文本导出 vs 原始 MusicXML：四川 2,703 片段 `tokens` **完全一致**，仅 3 处 `tonic` 字段差异（`-` vs `null`） |
| MusicXML ↔ txt 一致性 | 通过 | `_analysis/final_compare.py` | 正确合并 tie 后 707/707 格点完全一致；不合并 tie 则 656/707 |
| 拍号回退导致的错误纳入 | 已修复 | 构建日志对比 | 初版对元数据 `null` 回退到 XML 声明值，导致四川误纳 22 首（504→526 曲）。改为不回退后恢复 504 曲 |
| MIDI 交叉校验 | 已执行（不作基准） | 自写 SMF 解析器 | 707 首均可解析（`format=1`/`ntrks=2`/`division=1024`）。MIDI vs MusicXML 309/707、vs txt 312/707，差异双向；而 MusicXML vs txt 是 707/707。结论：MIDI 属另一条独立导出链路，**不作校验基准、本流程不使用**，见 `docs/codec.md` §8.1 |

主要产物校验值（`data/manifests/datasets.json` 自动记录）：

| 文件 | sha256 |
| --- | --- |
| `data/manifests/beijing.jsonl` | `c3d656e004b7926d24f54f8bb5b0d9e0903816ad8d50d2a6f47b57202b3f8139` |
| `data/manifests/guangdong.jsonl` | `c95c91bac7b77d315253f6a72306249ebcb60af957ef236753f65bc1fa531981` |
| `data/manifests/hainan.jsonl` | `0dd0670ce8ab31eba6823f3762fb5adae1eb8a0011d1e242535cf1485d74da72` |
| `data/manifests/hebei1.jsonl` | `db57047698db8156f1c71aff2c27184ec816f91c6939ed1e86b291300b66f6ea` |
| `data/manifests/hebei2.jsonl` | `c55223836ede0b020048221d7a4ea6900d3cbce38ffc18ce3229d7994f406ad7` |
| `data/manifests/henan.jsonl` | `2c9531a9916b94f716a0b817f60372e9c739d694c1b4462e5529de83649f7789` |
| `data/manifests/jiangsu1.jsonl` | `0897489dfc0eb408bbbc99dd09c97c5ec72e34a719d83f2e0db0a7dd9c18586e` |
| `data/manifests/jiangsu2.jsonl` | `bc04549a10f61467cc21322467b0611eee91fb0322015f34b69c7590aa30d871` |
| `data/manifests/jilin.jsonl` | `d855deefbc88eeaefabddc9979fa5687b64b5a29730ea2503c845ad03ba6f85f` |
| `data/manifests/shaanxi1.jsonl` | `668d65d02ba05d5f0328d7e47803f83dd9b96438bdc5872d49f64809fe2a2746` |
| `data/manifests/shanghai.jsonl` | `fbc522a9b5d355fd395b97adf6561affd926366d8d6d54ef5790bd5d54847b9e` |
| `data/manifests/sichuan1.jsonl` | `cebd22209b23386778a1cac63632ae5687eb69959db9cd13fbec4e3025a7ac82` |
| `data/manifests/tianjin.jsonl` | `98bb8d9b316546d659bad59923bcf5d13719b5888c3fb20432768e07f5980324` |
| `data/fixtures/fixture-01.jsonl` | `c827e353266bb45d6a333237f06789828160d891f28d2b8e7edd425e17bd1188` |

## 交接

- **B（扩散模型）**：读 `data/manifests/<卷>.jsonl`，用 `tokens`（32 个整数/片段）。
  词表 `0..127` 起音、`128` REST、`129` HOLD、`130` MASK。
  **可只取需要的卷**（如先只用 `sichuan1.jsonl` 跑通管线），也可拼接全部 13 卷做全量训练
  （各卷 `group_id` 已在全局空间唯一，直接 concat 不冲突）。联调先用
  `data/fixtures/fixture-01.jsonl`（`data_kind: fixture`）。
  **注意**：本版不做 tonic 移调，模型需自行学移调。
- **C（特征与统计）**：用 `song_id`（格式 `<卷>:<曲号>`）+ `group_id` 回连；
  重建统计可回连 `sample_id`（格式 `<song_id>:w<窗口序号>`）。每片段只覆盖 32 格，
  长曲被切多片，按曲汇总时注意同一曲多个片段是配对重复。
  **需 C 确认的统计口径**：txt 中 13,750 处「相邻同音事件对」里仅 67 处来自真正的 tie，
  其余是同音连奏，下游不可区分。这会作为「音程 0」进入平均绝对音程的分母。
  `research-plan.md` 只规定方向反转率去除同音后计算，未规定平均音程如何处理同音。
- **D（乐谱音频报告）**：`start_step` 是**整曲绝对坐标**，
  `bar_index = start_step // bar_steps` 定位小节（2/4 时 8，4/4 时 16）；`tonic` 可用于谱面标注。
  **随附 `.mid` 与主数据不一致，不可直接采用**；要导音频请解码本项目 token 重新渲染。
- **待核验**：
  1. 已接入 13 卷（9,740 首 MusicXML，筛后 7,512 首 / 33,488 片段）。
     `shaanxi2`（715 首）有元数据但缺 MusicXML，未纳入；补齐后可重跑自动加入。
  2. `MIDI` 与 MusicXML / txt 不一致，本流程不使用（见 `docs/codec.md` §8.1）。
  3. 上游 `meter` 来自 OCR 模型候选值（`human_verified: false`），非人工核定，
     报告正文不得称「人工核定拍号」。
  4. `docs/interfaces.md` 未改动；若 B/C 要求改音高编码或窗口长度，需先在 PR 上确认。
  5. 卷内同名曲未合并 `group_id`，仅有跨卷同名 437 组做了合并。
  6. **各卷内部 split 比例不严格 8:1:1**（跨卷同名组合并的副作用），全局仍为 80/10/10。
- **下一步**：B 用小样本跑通训练管线；D 用 `sichuan1:1` 等样例核对解码谱面。
