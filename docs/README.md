# BlindAssist 文档导航

[中文介绍](../README.zh-CN.md) · [English overview](../README.md) · [English quick start](QUICKSTART_EN.md) · [Code map](CODE_MAP.md) · [Contributing](../CONTRIBUTING.md)

## 我要把它跑起来

| 你的情况 | 从这里开始 |
| --- | --- |
| 只有电脑 | [第一次构建](QUICKSTART_ZH.md)；已有项目换机器，看[新电脑配置](NEW_COMPUTER_HANDOFF.md) |
| 有手机和 APK | [安装、核对版本、试用首页](DEVICE_REGRESSION.md) · [检查 TalkBack 和大字](DEVICE_REGRESSION.md#无障碍回归矩阵) |
| 还有眼镜 | [连接两块板、排查收不到数据](GLASSES_HARDWARE_ROUTE.md) → [试基础提醒或融合演示](HARDWARE_OBSTACLE_DEMO.md) |
| 想把一次测试录下来 | [采集、保存、导出 ZIP，检查有没有漏帧](PHONE_DATA_CAPTURE.md) |
| 要给别人演示 | [现场演示](DEMO_GUIDE.md) · [对外介绍模板](COMMUNITY_LAUNCH_KIT.md) · [各版本实际测过什么](../CHANGELOG.md) |

## 我想知道研究进展

先看[手机上已经能做什么](PROJECT_STATE.md)，再看[为什么选这些方案](CURRENT_DECISION.md)。下面每项的 `CURRENT.md` 是简版，具体数字、脚本和复现步骤在右栏。毕设已迁到[独立工作区](WORK_LINES.md)。

| 正在研究的问题 | 进展 | 找记录 |
| --- | --- | --- |
| 能否提前发现悬空障碍和玻璃门？ | [EgoGeom-Omni](../research/active/egogeom-omni-v0/CURRENT.md) | [模型、手机测试和复现](../research/active/egogeom-omni-v0/README.md) · [穿戴方案](../research/active/egogeom-omni-v0/cane_blind_band_probe/CAMERA_IMU_OPT_TOF_ARCHITECTURE.md) |
| 只用相机，提醒会不会太晚？ | [EgoClear](../research/active/egoclear-v0/CURRENT.md) | [模型与回放](../research/active/egoclear-v0/README.md) · [126 个场景的离线比较](../research/active/egoclear-v0/PHASE20_FRESH_UNSEEN_BLIND_PROBE_20261122.md) |
| 眼镜接上手机后，怎么标定和测距离？ | [实机融合](../research/active/hardware-bringup/CURRENT.md) | [硬件、标定与回放](../research/active/hardware-bringup/README.md) · [逐次运行记录](../research/active/hardware-bringup/RUNS.md) |

### 查旧实验

有些目录仍放在 `research/active/`，是为了让旧命令还能找到文件。

- [DTR 前方障碍感知](../research/active/dtr-r0/CURRENT.md)：保留模拟测距和融合对照。[原实验记录（Cane-complementary forward perception / retained DTR history）](../research/active/dtr-r0/README.md)
- [多帧记忆与提醒策略](../research/active/walk-alert-r0/CURRENT.md)：已结束。[为什么误报变多了](../research/active/walk-alert-r0/STAGE_SUMMARY_20261117.md)
- [L10 最后十米目标引导](../research/active/l10-r0/CURRENT.md)：已暂停。[原实验记录](../research/active/l10-r0/README.md)
- 文件已不在当前分支？按[历史索引](history-index.md)查原路径和提交。

## 我要改代码或复现实验

| 要做的事 | 说明和工具 |
| --- | --- |
| 从一个按钮找到实现 | [代码地图](CODE_MAP.md) · [独立演示和测试应用](../apps/README.md) · [脚本索引](../scripts/README.md) |
| 查论文、已有尝试和失败原因 | [研究知识库](../research/knowledge/README.md) · [研究工具](../tools/README.md) · [共用脚本](../scripts/research/README.md) |
| 设计对照、记录结果 | [实验流程](../research/WORKFLOW.md) · [正式评测与受保护数据规则](formal/RESEARCH_GOVERNANCE.md) |
| 找数据、模型或缓存 | [本地目录](LOCAL_ARTIFACTS.md) · [查已有文件](asset-management/README.md) · [跨实验复用](RESOURCE_FABRIC.md) · [配置模板](../config/README.md) |
| 选运行环境 | [本机和副机](HOST_RESEARCH_COMPUTE.md) · [Colab 与 Drive](operations/CLOUD_COMPUTE_COLABM.md) · [副机交接](operations/WORKER_HANDOFF.md) |
| 做仿真或搜索 | [CARLA](CARLA_PLAYBOOK.md) · [UE 数据](asset-management/UE_REUSE.md) · [SkyDiscover](SKYDISCOVER_PLAYBOOK.md) |
| 核对旧检测器的评测 | [图片与标注](BLINDASSIST_EVALSET.md) · [同设备比较](DETECTOR_BENCHMARK.md) |

## 我要维护或发布项目

- **交付 APK**：[构建与验证](RELEASE_AND_VERIFICATION.md) · [APK 归档](APK_ARCHIVE.md) · [无障碍检查记录](accessibility/DEFAULT_FLOW_AUDIT.md)
- **核对模型来源**：[随包模型](MODEL_CARD.md) · [第三方声明](../THIRD_PARTY_NOTICES.md) · [YOLO 导出记录](YOLO_EXPORT_PROVENANCE_RECEIPT.md) · [Android 实验模型接入条件](ANDROID_RESEARCH_PREVIEW_ADMISSION.md)
- **处理隐私和安全问题**：[私下报告](../SECURITY.md) · [威胁模型](THREAT_MODEL.md) · [开源目标与限制](OPEN_SOURCE_PUBLIC_VALUE.md)
- **维护仓库**：[文档写哪儿](DOCUMENT_GOVERNANCE.md) · [备份与恢复](operations/CRITICAL_EVIDENCE_BACKUP.md) · [Python 持续集成](operations/PYTHON_CI.md) · [Codex 工作流程](operations/CODEX_WORKFLOW.md)
