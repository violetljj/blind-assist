# BlindAssist · 避障项目约定

这是辅助盲杖使用者感知前方障碍的 Android 研究演示，不是安全认证产品。个人物品识别和论文归 [Graduation](docs/WORK_LINES.md)；两边可共享数据和结果，不共享决策或授权。

在主力机的 `linnan/linnan` 工作区，若未加载外层约定，先读仓库上一级的 `../AGENTS.md`，核对本机存储与交付授权。其他克隆不继承这份授权。

## 按任务找入口

局部问题从相关文件开始；不清楚当前能力或优先级时查[项目状态](docs/PROJECT_STATE.md)。编辑和暂存前查 `git status --short`，归属不清再用 `scripts/show_worktree_scope.ps1`。

- **Android、CameraX、UI**：从[代码地图](docs/CODE_MAP.md)定位真实入口，区分首页、融合演示、调试页和独立 App。按[验证分级](docs/RELEASE_AND_VERIFICATION.md#验证分级)选测试和构建。Gradle 走 `pwsh -NoProfile -File scripts/run_android_gradle.ps1 <tasks...>`。环境缺项用 `pwsh -NoProfile -File tools/ba.ps1 doctor <profile>`。
- **提醒问题**：先查哪些输入参与判断，再追到触发和实际出声或震动。例如，使用 H3 固件时，[开始辅助](docs/HARDWARE_OBSTACLE_DEMO.md#开始辅助)按测距判断，画面只供预览。入队不等于听到，回放不能代替实时佩戴验证。
- **真机、ADB、时延或稳定性**：改风险规则、设备行为或交付 APK 时做[真机回归](docs/DEVICE_REGRESSION.md)。当前首页不用旧 `run_device_regression.ps1`，它会清应用数据和设备日志。未测项标 `NOT_TESTED`。
- **无障碍**：界面、反馈、导航或输入有变，按[无障碍矩阵](docs/DEVICE_REGRESSION.md#无障碍回归矩阵)选自动化与 TalkBack 等实测。
- **眼镜、ESP32、网络**：查[硬件接入](docs/GLASSES_HARDWARE_ROUTE.md)。代为扫描、发现、配对、控制设备、采集数据或刷固件须明确授权。
- **文档、目录、产物**：查[文档约定](docs/DOCUMENT_GOVERNANCE.md)。本机数据、构建产物和临时文件放在 Git 忽略的 [artifacts.local/](docs/LOCAL_ARTIFACTS.md)，模型放 `artifacts.local/models/`。不提交凭据、私有配置或原始采集。

## 研究与外部操作

研究任务先看[研究决定](docs/CURRENT_DECISION.md)和相关 `research/active/<route>/CURRENT.md`。未提交的候选不是已采纳的结论。缺基线或继承依据时用 `python tools/knowledge.py context --route <route> --limit 4 --query <question>`。用 SkyDiscover 时另看[手册](docs/SKYDISCOVER_PLAYBOOK.md)。

- **EXPLORE（默认）**：工程、诊断、试验。原因不明时，选最能区分几种解释的观察或对照，按实际收益、稳定性和成本取舍。可修复数据源并复跑原 Development 场景。按[数据与记录规则](research/WORKFLOW.md#data-and-run-records)保留原输出、失败和覆盖范围，每次实验追加到本路线 `RUNS.md`。无可评样本不判算法失败。
- **正式研究**：确认性研究走[研究流程](research/WORKFLOW.md)。访问受保护的盲测或最终结果、产出关键结论数字（`FINAL`），或正式变更主线、基线或受管复用资格时，研究流程和[正式治理](docs/formal/RESEARCH_GOVERNANCE.md)都适用。受保护的外部调用中断，除非服务方能证明未消耗机会，否则记 `in_doubt`，不擅自重试。
- **EXTERNAL**：发布、部署、凭据、隐私、破坏性外部操作或真人安全声明，先核对相应授权和证据；APK 交付与归档按[发布指南](docs/RELEASE_AND_VERIFICATION.md)。缺口只限制有关操作和结论，继续独立获准的工作。

实验或有预算的任务，在原记录写明目标、可调范围、交付物、适用的对照、预算与单位、停止条件。实验冻结前做[决策检查](research/WORKFLOW.md#decision-check-before-freezing)。遵守停止和重试规则：预算有余不等于可以重启或另开一轮；旧失败也不排除授权范围内机制不同的新假设。

### 证据边界

- 不编造测量、来源、标注、许可、凭据、同意或授权。公开可读不等于有使用或再分发许可。分开处理公开目标、在线观测、评测真值、候选、选择和交接记录。在线观测不得读取评测真值或受保护结果。参与开发或选择的数据换目录也不能当独立确认。
- `UNKNOWN`、`NOT_EVALUABLE` 表示无法判断或评估，不能当作否定结论。没响不代表能通行。区分合成、回放、模型评阅和真机证据；误报帧数不是提醒次数，局部提升不证明安全。创新主张另需证据。
- 报告用中文，先讲效果和代价，给出单位、分母、覆盖与关键局限。有待决定的事就说明下一步。
- 决策变化才更新相应当前页，约 3 KiB；保留历史，细节放结果和日志。

## 算力与交付

- 长任务或远程计算按[主机手册](docs/HOST_RESEARCH_COMPUTE.md)选执行位置，记录实际后端。付费前核实资源归属、预算和释放条件。
- Colab 与 Drive 按[云端手册](docs/operations/CLOUD_COMPUTE_COLABM.md)留日志、保活并核验回写。开卡前查全池余额与活跃会话，不碰他人任务。无论成败或中止，及时 `stop` 本任务不再使用的实例并确认释放。
- `git diff --check`；改常用链接跑 `scripts/check_docs_index.ps1` 并核对锚点，改布局跑 `scripts/check_project_structure.ps1`。出现失败或影响集成时补验。检查通过且覆盖验收条件就交付。
- 只暂存本任务的文件或差异块，保留并行改动。按工作区授权推送并核对远端提交；未经明确授权不改写历史、强推、删分支或改远端。
