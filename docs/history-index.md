# 查找旧实验和被移走的文件

**先查当前分支，再查归档。** [项目状态](PROJECT_STATE.md)和[研究决定](CURRENT_DECISION.md)说明现在在做什么。旧记录中的“下一步”和 `ACTIVE` 是当时的状态。

- 查某个实验停在哪儿：在 [experiments/index.jsonl](../experiments/index.jsonl) 搜名字、提交号或旧路径。
- 查数据集数量和清单校验值：看 [汇总 CSV](../data/dataset-ledger-summary.csv) 和 [清单说明](../data/dataset-ledger-manifest.json)。完整清单和原始数据不随仓库下载。
- 2026-08-05 的 [数据缺口](../data/dataset-ledger-20260805/DATASET_GAPS.md) 和 [来源角色冲突](../data/dataset-ledger-20260805/SOURCE_ROLE_CONFLICTS.md) 现在与清单放在一起。旧账里的同名根路径指这两份快照，不代表今天的库存。
- [2026-08-24 界面检查](assets/ui/design-qa-20260824.md) 随历史界面素材保存。文中的本机截图路径仅作追溯。
- 查本轮文档整理前的原文：在仓库根目录运行 `git show 064d3435:docs/PROJECT_STATE.md`，把冒号后的路径换成要看的文件。只读，不切分支。

## SANPO

2026-08-26 整理前的代码和报告保存在标签 `archive/pre-agent-surface-2026-08-26`。直接看[连续场景评测集](https://github.com/violetljj/blind-assist/blob/f01a0072160f9b14c0debaf912bd67a4efb52772/docs/SANPO_SEQUENCE_EVALSET.md)和[从更新记录移出的 SANPO v2/v3 实验](https://github.com/violetljj/blind-assist/blob/f01a0072160f9b14c0debaf912bd67a4efb52772/docs/history/project-materials/SANPO_RESEARCH_HISTORY_FROM_CHANGELOG_2026-08-13.md)，或从 Git 读取：

```powershell
$tag = 'archive/pre-agent-surface-2026-08-26'
git tag --list $tag
```

如果没有输出，先运行 `git fetch origin tag archive/pre-agent-surface-2026-08-26`。再按需查文件：

```powershell
git show "${tag}:docs/SANPO_SEQUENCE_EVALSET.md"
git show "${tag}:docs/history/project-materials/SANPO_RESEARCH_HISTORY_FROM_CHANGELOG_2026-08-13.md"
git show "${tag}:scripts/build_blindassist_evalset.py"
git ls-tree -r --name-only $tag -- scripts | Select-String 'detector|depth_fusion'
```

旧脚本可能依赖当时的固件、本地模型和目录。查看代码不需要把脚本复制回当前仓库。要恢复一项已经结束的研究，先说明有什么新信息、打算验证哪个问题，再决定是否重启。

## 标签之后结束的实验

以下记录晚于上面的标签，查对应的最后一次提交。用法同样是 `git show 提交号:文件路径`。

| 实验 | 提交 |
| --- | --- |
| GRAIL R1C-L | `15fddda3a8c58b0287feb04cd20d72ac59934eee` |
| 未见地点路由（unseen-location router） | `ebc003eb427187bf6f5d26fce17dca67cc30abd4` |
| GRAIL G0/G1 主动几何与多视角外观（G1） | `4db9a11964ff9af9b5b500d59a60d8bb6fc0213b` |

已用于调参或选择方案的 GRAIL 数据，以及此前的动态风险信号，不能通过改名字或重新调参变成未见过的测试数据。
