# 为什么开源 BlindAssist？

看到一次正确提醒很容易，弄清楚它为什么有时不响、有时又响个不停，才是这个项目想让别人也能参与的事。BlindAssist 公开 Android 实现、测试方法和失败记录。即使没有眼镜，你也可以从一段代码、一组对照结果或一次界面检查开始。

## 可以拿它做什么？

- **学 Android 开发。** 从[首页按钮](CODE_MAP.md)一路看到硬件连接、判断和语音反馈。相机画面显示正常，为什么测距断开后不能继续提醒？[硬件指南](HARDWARE_OBSTACLE_DEMO.md)列出了这些状态。
- **改进无障碍体验。** 用[真机检查方法](DEVICE_REGRESSION.md#无障碍回归矩阵)试一次从启动到结束辅助的完整操作。按钮够不够大、读屏顺序对不对、断线后听不听得懂，可以分别记录。
- **复核算法取舍。** [多帧记忆实验](../research/active/walk-alert-r0/CURRENT.md)里，让系统记住刚看到的物体，确实能减少迟报。可行人走开后，提醒还在继续。仓库保留了这类没有采用的方案、比较条件和原始报告链接。
- **检查随包文件。** [模型卡](MODEL_CARD.md)说明检测器从哪来、对哪些场景不可靠；[文件清单](../config/public_release_assets.json)记录文件大小和 SHA-256。[发布检查](RELEASE_AND_VERIFICATION.md)说明怎样核对手里的 APK。

## 哪些东西没有随代码公开？

手机在本地计算，但眼镜会通过局域网传输画面和读数。[采集导出](PHONE_DATA_CAPTURE.md)的 ZIP 可能包含路人或私人信息。原始录像、设备日志、受限数据和实验模型不因开源就可以随意转发。第三方模型、数据、依赖和媒体仍按各自的[许可说明](../THIRD_PARTY_NOTICES.md)处理。

项目希望通过降低学习和参与门槛，支持联合国可持续发展目标 10“减少不平等”。这是目标，不能据此声称已有广泛采用或实际用户收益。项目没有取得安全认证；不能用它替代盲杖、导盲犬、专业出行训练或个人判断。

## 怎样参与维护？

[贡献指南](../CONTRIBUTING.md)列出适合入手的问题。维护工作包括整理问题、审查改动、补回归测试、核对依赖和许可、核实实验记录、修正文档和处理安全报告。

Codex 等工具可以协助这些工作。[本地和 CI 检查](operations/CODEX_MAINTAINER_AUTOMATION.md)能发现缺失的文件、失效链接和部分模型文件变动，但工具输出不能代替授权、用户同意或设备测量。隐私和安全问题请[私下报告](../SECURITY.md)。

## Application summary (English)

BlindAssist is an open Android prototype for studying obstacle alerts. Contributors can trace an alert from sensor input to spoken feedback, test the interface with a screen reader and inspect why an experiment was rejected. The project shares code and evaluation methods, not private recordings or a promise of safe navigation. Support would go toward issue triage, review, regression tests, dependency and license checks, documentation and security work.
