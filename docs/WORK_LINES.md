# 避障和毕设分别在哪儿做？

**眼镜避障留在 BlindAssist，个人物品识别和论文工作在 Graduation。** 两边可以用同一份数据，但各自决定做什么、提交哪些改动。

| 要做什么 | 从哪里开始 |
| --- | --- |
| 接眼镜、改 Android 提醒、评估头部或身体前方的障碍 | 本仓库的[项目状态](PROJECT_STATE.md)和[研究决定](CURRENT_DECISION.md) |
| 做 ORBIT 等个人物品识别实验、写开题报告或论文 | 主力机上的 `E:\Graduation`。先读那里的 `README.md`、`docs/PROJECT_STATE.md` 和 `docs/RESOURCE_INDEX.md`。这些文件不在本仓库。 |
| 找以前的手机教学演示 | [独立应用](../apps/demos/teachable-object-app/README.md)仍在这里，复用本项目的构建环境，不是避障 App 的入口。 |

## 两边怎么共用数据？

主力机上，两个工作区通过各自的 `artifacts.local/` 访问同一个 F 盘目录。不必再复制一份模型或录像。新实验单独建输出目录，别覆盖另一边的文件。具体位置见[本地目录说明](LOCAL_ARTIFACTS.md)。

引用对方的结果时写清来源、数据划分、哪些样本已经看过、指标的分母和单位，以及结论适用于什么场景。比如，避障实验已经用来选过模型的一段录像，换到毕设目录也不会变成一次独立测试。

## 旧记录在哪儿？

- 2026-10-16 迁移时，`assistive-thesis-screen` 和 `assistive-object-finding` 的源码、结果和运行记录移到 Graduation 的 `research/active/`。迁移前版本仍能从本仓库 Git 历史找回。旧 CNH 论文在 Graduation 有注明来源的副本。
- 硬件接入、DTR 的原始方案、失败记录和固定版本仍在这里。迁移当时副机上已有的毕设任务沿用了原目录、恢复状态和累计预算，没有重新启动；后续记录在 Graduation 查。
