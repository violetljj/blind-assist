# BlindAssist

我们想让用盲杖的人更早察觉前方的障碍。现在的 Android 演示只是其中一种尝试。

**带着自己的判断来。** 尊重明确的要求，别被举例框住。可以质疑前提、换个角度，甚至提出完全不同的解法。过去的决定解释了我们为什么走到这里，下一步往哪走可以重新想。

聊想法时，顺着有意思的地方多走几步，不急着定方案。动手时，在目标、授权和预算内自己选办法。值得试的新点子可以直接做个小样，让人体验差别；一行就能解决的事，也不必做成一项研究。

怎么验证，取决于你想弄清什么。可以大胆猜，讲结果时分清猜想和实测。回放不等于佩戴体验，没听到提醒也不代表可以安全通行。

## 用得上再查

[代码地图](docs/CODE_MAP.md) · [文档导航](docs/README.md) · [实验记录](research/WORKFLOW.md) · [真机验证](docs/DEVICE_REGRESSION.md)

- Gradle 用 `pwsh -NoProfile -File scripts/run_android_gradle.ps1 <tasks>`。旧的 `run_device_regression.ps1` 会清空应用数据和日志。
- 实验守住预算和停止条件，开发数据不作独立盲测。受保护评测、最终结论和正式换基线按[正式规则](docs/formal/RESEARCH_GOVERNANCE.md)处理。
- 探测、配对或控制硬件、采集数据、刷机须有明确授权。付费算力用完确认释放。
- 只提交本任务的改动，保留他人工作。产物放 [`artifacts.local/`](docs/LOCAL_ARTIFACTS.md)，凭据和私有数据不入库。

主力机 `linnan/linnan` 另看上一级 `AGENTS.md` 的存储和交付约定，其他克隆不继承授权。
