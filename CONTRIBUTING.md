# 工作与 Git 规范

## 开工和交接

1. 在 GitHub 开 Issue，写清人类负责人、预计修改路径、输入、交付物和通过条件，关联阶段与依赖。首轮四个 Issue 分别对应[四人分工](docs/research-plan.md#四人分工)，每个 Issue 写明一位下游验收人。
2. 负责人和 Agent 从更新后的 `main` 开任务分支。同一时间并行的 Agent 使用独立分支和 worktree 或独立克隆。涉及别组负责的路径或共享接口时，在 Issue 或 PR 上协调后再一起修改。
3. 用小样本验证，保留命令、输入版本、运行记录和真实结果。跨角色交接时指出下游要读取的路径、字段、版本及未完成的检查。更改实验条件时同步更新配置、结果说明和受影响的图表。
4. 用 PR 合并，一个 PR 聚焦一个可评审的改动。提交前查看完整 diff。本组负责人对 Agent 修改负责，合并前由另一位成员实际评审。共享接口改动请一位消费方复核，正式结果请一位组员按凭据抽查或小跑。

## Git 与 GitHub

- 主分支为 `main`。常规改动走 PR，建议 squash merge。禁止强推主分支和已经共享的任务分支。同步任务分支可合入 `origin/main`，发现冲突先核对双方改动。
- 分支名使用 `codex/<github账号>/<issue编号>-<简短主题>`，例如 `codex/alex/12-token-codec`。提交标题使用 `type(scope): summary`，例如 `feat(data): add melody token codec`，类型可用 `feat`、`fix`、`docs`、`test`、`refactor`、`chore`。
- PR 写明关联 Issue、改动和验收证据，使用[默认模板](.github/pull_request_template.md)。确实完成 Issue 才用 `Closes #编号`，部分交付使用 `Refs #编号`。合并前确认评审意见已处理、本 PR 的小样例检查已通过，以及应提交的[变更片段](CHANGELOG.md)已包含。
- 一次正式实验从确定的代码和数据版本开始。归档配置、轻量结果表、运行清单和有再分发依据的报告附件。原始数据、批量产物和模型权重保存在仓库外或本地忽略目录。共享大文件时给出组员可访问的位置、版本、校验值和用途。凭据放在本地环境变量或 GitHub Secrets。
- 维护者在有权限及功能可用时为 `main` 配置 PR 合并、至少一位批准者、禁强推。有稳定的自动检查后再设为必过项。分支保护尚未启用时，由组员按同一流程人工检查。[GitHub 分支保护文档](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)

### 首次同步

先用 `git ls-remote --heads origin` 确认 GitHub 上的分支。命令成功且没有任何分支时，由仓库维护者审核并在 `main` 创建首个提交，然后运行 `git push -u origin main`。其余成员等这一步完成再克隆、领 Issue、开分支。如果远端已有历史，先以远端为基线保留双方内容，把这批文档作为 PR 引入。查询失败时先恢复远端访问再判断。

### 日常分支示例

```bash
git status --short
git switch main
git pull --ff-only
git switch -c codex/alex/12-token-codec
# 开发、验证并写变更片段后，只暂存本任务涉及的文件
git add -- src/data/codec.py changelog/2026-11-29-alex-issue-12-token-codec.md
git diff --cached
git commit -m "feat(data): add melody token codec"
git push -u origin codex/alex/12-token-codec
```

并行任务可从远端主分支另开一个 worktree。进入新目录后在其任务分支上提交。

```bash
git fetch origin
git worktree add -b codex/alex/13-train-model ../music2026-issue-13 origin/main
```

## PR 验收口径

| 改动 | 随 PR 给出的检查 |
| --- | --- |
| 数据/编码 | 划分无曲目组交叉，编码解码往返，小样本谱面对齐，筛选前后计数 |
| 模型/采样 | 加噪边界、可见位置保持、最终无掩码，训练或采样小跑有实际日志 |
| 分析/图表 | 合成样本上的特征定义检查，配对键和样本数对齐，图表可从指定输入重生成 |
| 报告/附件 | 正文数字对应可信运行，图与谱可读、音频可播，引用及附件路径有效 |

记录相关检查的通过、失败或未运行及具体原因。合成联调、真实小跑和正式实验分别标注。若外部资源导致正式实验暂不可跑，可在 PR 标明影响并由评审者决定适用范围。依赖该实验的结论随实际运行更新。
