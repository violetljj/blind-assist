# BlindAssist 更新记录

> 这里按版本记录 App 的变化。“Unreleased” 是源码中尚未单独发布的改动，旧 APK 不一定包含。看[现在能做什么](docs/PROJECT_STATE.md)、[为什么选这些方案](docs/CURRENT_DECISION.md)或[查找旧实验](docs/history-index.md)。

## Unreleased

**以下功能已进源码，主应用版本号仍为 10.20.1。** 首页“开始辅助”的判断和提醒方式没有变，随包的 YOLO11n 模型也没换。

- **[记录提醒对照](docs/HARDWARE_OBSTACLE_DEMO.md#同一趟基础测距和融合各会提醒几次)**：在融合演示里选横杆、正对玻璃门、路过橱窗或空走廊。标记起点和参考线，停止后看基础测距和融合各发了几次提醒请求。只有融合出声，另记语音引擎回调；判断是否真的响了需要现场录音。默认关闭，不保存画面或声音。

- **融合演示**：停止演示后，可以在“深度模型”里切换默认的 DAV2-S 和另行部署的 UniDepth-V2-S（方向 A）。新模型已在手机上回放旧录像，尚未接眼镜实时验证。[安装和使用](docs/HARDWARE_OBSTACLE_DEMO.md#安装融合模型) · [回放记录](research/active/hardware-bringup/DIRECTION_A_APP_INTEGRATION_20261118.md)
- **EgoGeom 调试页**：可用手机相机和运动传感器测试测距与玻璃识别。新增 Kotlin 时序计算、风险判断和 QNN 原生运行库。`EgoGeomWearableDemoActivity` 只在调试包里，不在首页。[打开方式](research/active/egogeom-omni-v0/README.md#怎样打开手机上的调试页)
- **独立应用**：新增 [EgoClear 手持演示和真机测试](research/active/egoclear-v0/README.md)，模型需单独部署。[个人物品识别](apps/demos/teachable-object-app/README.md)可以复用教过的物品特征，保存前会提示可能的混淆，支持撤销和成对展示。
- **无障碍**：使用大字体时，首页提醒频率和设置选项改为纵向排列，每个选项可独立识别和点击。感谢 [@Vaishnavi220506](https://github.com/Vaishnavi220506) 的 [PR #49](https://github.com/violetljj/blind-assist/pull/49)。TalkBack、显示缩放和权限恢复还需[实机检查](docs/accessibility/DEFAULT_FLOW_AUDIT.md)。
- **开源维护**：补充维护规则、引用信息、Dependabot、[模型卡](docs/MODEL_CARD.md)和[模型文件清单](config/public_release_assets.json)。CI 检查公开文件是否齐全，核对随包模型的大小和 SHA-256。
- **发布流程**：推送版本标签时，GitHub 会验证调试签名的评估包，生成 `SHA256SUMS`、文件清单和验证说明。检查失败就停止，不会生成生产签名包。[发布步骤](docs/RELEASE_AND_VERIFICATION.md)

## 10.20.1 — 2026-10-14（演示包）

- 融合页改为取景器式设计：去畸变画面满宽铺在顶部，判决与距离叠在画面上；报警时取景器描边发光；人形示意头部/身体两区；底部为相机式开始键与语音/震动按钮。
- 预览改为与数据采集页相同的做法：独立低优先级线程只解码最新帧，仅去畸变、不做增强，约 15 帧/秒，只触发画布重绘；显示层对结果保留 1.5 s、报警保持 0.7 s，固定占位，避免闪烁和跳动（语音仍按 750 ms 规则）。
- 新增 `demo` 构建类型（同包名、同调试签名、不可调试），可由系统预编译。实机（S24 Ultra，已轻度发热）上 ToF 推理每帧由约 300–400 ms 降到约 42 ms，8 帧历史不再被丢帧清空；调试包仍用于 run-as 取数。

## 10.20.0 — 2026-10-14（演示包）

- 首页新增"融合演示"入口；融合页改为演示界面：大号判决卡片、头部/身体区状态与来源（ToF/RGB）、画面上叠加两区报警框、8×8 ToF 热力图、开发者详情折叠。
- 融合页新增语音与震动：首次确认报警立即播报（含距离），持续时每 6 秒重复，从不播报"安全"。
- 默认开启"演示规则"：相机←ToF 外参俯仰置 0（保留 yaw/roll），并按 IMU 步态区分走/停，RGB 盒内深度与 ToF 盒内距离须在 1.8 m（走）/ 0.8 m（停）内才计入；可在停止后关闭，回到原冻结 v2。依据仅为已用开发数据与 ADT 代理评测，不是新冻结检验。[外参](research/active/hardware-bringup/CAMERA_PITCH_EXTRINSIC_DEV_20261014.md) · [走/停](research/active/hardware-bringup/TASK_METRIC_SPEED_DEV_20261014.md)
- 首页入场、切换页与默认辅助页的判决、展开区加入过渡动画。已覆盖安装到 S24 Ultra 并检查静态界面；硬件未上线，实时融合与播报尚未实机验证。

## 10.19.4 — 2026-10-14（试用包）

- 数据采集预览新增可独立切换的去畸变与轻增强，默认开启；关闭后可比较原始画面，选项持久保存。
- 复用已有 Atom 标定；缺失或尺寸不符时提示并保留原始视场。原始 JPEG、导出和模型输入保持原口径。本轮无在线手机，尚未覆盖安装或验证真机帧率。[试用与验证](research/active/hardware-bringup/ATOM_PREVIEW_POSTPROCESS_DEV_20261014.md)

## 10.19.3 — 2026-10-13

- 修复旧连接排出的缓存帧干扰新连接等待计时、导致过早重复重连的问题；保留原始帧保存和既有超时规则。
- 配套 Atom/H3 固件在有活动传输时暂停热点偏好扫描和迁移，空闲后恢复热点优先；真实掉线仍正常重连。[修复与实机记录](research/active/hardware-bringup/HOTSPOT_PRIORITY_20261013.md)

## 10.19.2 — 2026-10-13

- 数据采集页将 RGB、ToF、IMU 实时预览与开始／停止按钮放在相邻区域，导出任务与连接记录移到下方；预览尺寸及记录机制保留。
- 两板固件改为已配置手机热点优先，热点不可用时回退原 Wi-Fi；连着原 Wi-Fi 时自动检查并切入重新开启的热点。[切网与验证记录](research/active/hardware-bringup/HOTSPOT_PRIORITY_20261013.md)

## 10.19.1 — 2026-10-13

- 采集相机增加有界完整JPEG预读，最新预览不再等待同步写盘；保留逐条持久保存、停止排空和显式缺口，防止旧连接时间戳误报新连接已就绪。
- 本机同12秒录制窗口预览12.6→23.7fps，IMU缺序号201→0；另30秒三路连续录制及原始文件/索引检查通过。帧率仍取决于设备、网络和场景。
- 融合实验纳入因果RGB历史/代次修复，修复float32深度边界与退化最小二乘差异；缓存插值表并使用保持Float顺序的原生预处理，手机中位296.67→12.69ms、3198132个Float逐位一致。新增分段计时；上述耗时不含模型推理。模型、阈值及默认辅助保持。
- 已保留手机数据安装；用户本轮不便佩戴，完整实时RGB融合仍待验证。[工程与工具记录](research/active/hardware-bringup/FUSION_INPUT_AND_MEASURED_GEOMETRY_DEV_20261013.md)

## 10.19.0 — 2026-10-13

- 新增“数据采集 → 打开融合实验”独立入口，显式开始后显示头部／身体的 ToF 强档或 RGB 融合结果，并作 2/3 帧确认；提供低头看空地的安装高度标定。
- 实验页静音、无震动，停止或离开页面即结束；首页默认辅助继续使用 H3 基础 ToF。
- 已安装工程实验，设备模型/数值检查通过；佩戴状态下的实时 RGB 分支和完整融合仍待验证，不构成新录制冻结评价通过。[工程记录](research/active/hardware-bringup/MOBILE_FUSION_INTEGRATION_20261012.md)

## 10.18.0 — 2026-10-12

- 采集页新增持久化连接记录，显示各路观察到的异常、连接尝试和恢复耗时，支持展开最近历史。
- ZIP 导出改为独立前台任务，离开页面仍继续；提供通知进度、取消和重新选择位置重试。系统中断后明确标记任务未完成，原始记录保留。

## 10.17.2 — 2026-10-12

- 无线辅助的基础 ToF 判决随新样本在来源线程计算一次，避免主线程逐显示帧重复计算；每次轮询仍独立检查过期、停止和连接状态。
- 增加真实 Android 时钟下的辅助页绘制、进程 CPU 和数据连续性诊断；可选 Compose 跟踪用于定位慢帧。试验性界面更新方案实测退化，未纳入本版；不宣称帧率或续航明显提升。

## 10.17.1 — 2026-10-12

- 修复首页切换提醒频率会覆盖语音风格、震动强度和关怀模式的问题；现在只改变提醒频率。
- 大字号／窄屏采集预览改为纵向自然高度布局；IMU 开关整行可点，并提供完整读屏标签。
- 重连按钮随大字体增高，避免固定高度裁剪。

## 10.17.0 — 2026-10-12

- “开始辅助”自动识别当前 H3 TCP CNH 固件，恢复相机与基础测距同屏工作，保留旧 UDP 设备兼容；H3 输入中断后重新连接。
- 首页语言、语音风格、震动强度、关怀模式及提醒频率接入辅助页面；页面语音／震动开关同步回首页。持续提醒间隔为 20／12／6 秒，不修改检测阈值。
- 主要界面显示直观状态与恢复操作，算法诊断折叠到详情；旧单区设备入口及旧相机场景选项明确标注适用范围。
- 首页、辅助、采集及设置统一暖白和深绿主题；状态与主要操作前置，统一圆角、按钮和间距。辅助页移除预览渐变覆盖，采集继续使用事件驱动 Canvas 预览，不增加持续动画。
- H3 使用接收时间新鲜度，不把它当作曝光时龄或同步依据；该模式使用基础 ToF，暂停 A+LOCAL，留证保留时间语义。

## 10.16.7 — 2026-10-12

- 采集页保持前台时，断线输入按退避间隔自动重连；已有中断段保留，恢复后需手动开始新段。离开页面、手动断开或修改地址取消旧连接计划。
- 相机新帧直接触发后台预览解码，取消 16 ms 轮询等待，合并重复通知并只显示最新帧。
- 配套 Atom 固件增加 64 条 IMU 历史队列与独立客户端游标，吸收短时接收停顿；溢出和过期丢弃可诊断，原始序号和时间戳保留。
- 修复寻找设备时编辑地址可能卡住忙碌状态，以及连接切换尚未完成时过早开始采集的问题。

## 10.16.6 — 2026-10-12

- 停止采集时等待已接收的相机帧完成保存，避免慢写盘超过 1.5 秒时提前结束；停止耗时取决于剩余写入。
- 配套 H3 固件在启动探测失败后执行一次 I²C 总线释放并重试，提供首次失败与恢复诊断；采集中不自动重启传感器。

## 10.16.5 — 2026-10-12

- ToF/IMU 网络接收与解析、同步写盘分开，增加有界预读缓冲以吸收短时写盘停顿；保留实际读取时间、字节顺序和逐条落盘。
- 停止采集时排空已接收缓冲再保存尾行和最终状态；缓冲满时施加背压，不覆盖旧数据。
- 新段过滤开始前收到的排队数据，避免把预览积压混入本段；原有启动配置和 IMU 起始参考仍保留。

## 10.16.4 — 2026-10-12

- 前台采集区分画面过期和录制中断：2 秒无更新显示逐路等待，超过 8 秒才结束；短暂恢复记录缺口，真正断线仍保存中断段。
- 保留最初断开的输入及错误原因，避免被其他输入的停止消息覆盖；相机读取容忍短时网络停顿。
- 配套 H3 固件延长发送停滞/整行期限到 2/5 秒，并提供发送失败原因、字节数及耗时诊断。

## 10.16.3 — 2026-10-12

- 相机新画面只触发画布绘制，预览固定周期取最新帧，减少界面重排与解码后的额外等待。
- CNH / IMU 分片批量组包，减少接收处理开销；停止 Atom 时先断开 HTTP，减少阻塞读取造成的关闭等待。
- ZIP 缓冲批量写入，JPEG 不再重复压缩，文本采用快速压缩；增加导出进度、耗时和系统文件选择器重建后的会话恢复。
- 原始 JPEG、传输字节、独立时间戳和逐条同步落盘规则保留；ZIP 文件体积可能增加。

## 10.16.2 — 2026-10-12

- Atom 画面独立解码与刷新，积压时只预览最新帧；图像方向在绘制时变换，减少复制和界面重组。
- 连接、停止与状态读取移到后台执行，保存文件流复用；仍保存收到的原始三路记录并逐条确认落盘。
- 修复保存与重连交错、状态时钟误判过期的问题，调整三路预览布局，完整显示网格和 IMU 轴说明。

## 10.16.1 — 2026-10-12

- 按实际头戴采集用途改用 Atom 相机；保存其原始 MJPEG 中的 JPEG 与设备/手机接收时间，不再调用手机后置相机。
- 采集页同时预览 Atom 画面、ToF 8×8 距离网格和 IMU 姿态/六轴，便于采集前检查三路数据。沿用既有支架画面方向，原始图像与 ToF 区序不改。

## 10.16.0 — 2026-10-12

- 首页新增“数据采集”：手机后置相机 RGB 与 H3 Wi-Fi 完整 8×8×16 ToF CNH，按段开始、停止、本地保存，可填写场景备注并导出 ZIP。
- 采集页支持自动寻找 ToF 和 Atom。Atom RGB 和 XIAO ToF 固件可记住局域网与手机热点，断网后轮换重试；网络凭据通过 USB 配置。
- 支持同时保存 Atom BMI270 原始六轴、俯角/横滚和独立时间戳；每个 ToF 帧记录 IMU 接收时间对齐索引与残差。
- 保留原始直方图/距离/有效性、序号和独立时间戳；断连、后台及写入失败保留已有记录，异常退出记录可找回导出。
- 原始 RGB 帧约 10 Hz；采集时保持页面打开。此功能未建立曝光同步、手机 RGB/ToF 外参标定或障碍真值。

## 10.15.1 — 2026-09-23

- 修正入口误解：恢复原首页为 launcher；打开 App 不自动启动硬件采集或避障推理。
- 原首页“开始辅助”启动当前 A+LOCAL 硬件算法，沿用首页语音/震动开关；不再启动旧手机摄像头检测。点击“结束辅助”返回首页并停止会话。
- A+LOCAL 模型、阈值和未标定实验边界不变。

## 10.15.0 — 2026-09-23

- 硬件页面增加默认开启、可切回基础 ToF 的 A+LOCAL 实验模式；冻结 A 几何评分、LOCAL 树模型和阈值，手机离线推理，不重训、不修改研究结果。
- 实物适配使用中心 16:9 裁剪、名义视场和粗朝向、区域中心径向转轴向近似，明确显示未标定；相机失效暂停 LOCAL，ToF 失效停止判断，计算后的过期输入被拒绝。
- LOCAL 单独触发不伪造距离或目标位置，保留 UNKNOWN；留证/回放保存实际模式状态与原判决。

## 10.14.0 — 2026-09-23

- 新增最近最多 20 秒 / 256 帧的本地留证：保存原始区域、判决、流状态、时龄和语音入队/震动请求。默认不保存画面，可开启最多 2 Hz 的 320×240 抽帧。
- App 内支持列表、时间轴、播放/暂停、原判决回放、手动导出和确认删除；回放无语音/震动，页面重建后恢复为暂停回放。记录位于私有不备份目录，不自动上传或删除。
- Wi-Fi 相机和 ToF 分别过期：相机不可用时明确进入仅测距模式；ToF 不可用时只显示新鲜画面，不继续障碍判决。
- 新增背景/中心/左/右四步安装粗检查，每步至少 5 个新帧；只报告声明位置与测距变化的一致性，不标定视场、不修改判决参数。

## 10.13.0 — 2026-09-23

- App 启动优先进入实物前视感知，原首页保留在“更多功能”；离线时可直接重新发现并连接。
- 障碍首次触发立即提醒，持续触发每 12 秒提醒；测距较上次提醒缩短至少 300 mm 且间隔至少 1 秒时追加提示。短暂非触发不重复启动事件，不播报安全或可通行。
- 有效实时数据中断只提醒一次，恢复时明确提示；回放不发语音或震动，离开页面停止反馈。
- 语音和震动独立开关并保存设置。基础 ToF 几何规则、固件、10 Hz 采样与数据过期门槛不变。

## 10.12.1 — 2026-09-23

- ToF 按用户要求固定 8×8 / 10 Hz，改为租约式 UDP 最新样本主动推送，取消高频 HTTP 取数。
- 显示取数跟随屏幕刷新，增加相机采集、传输、解码及复制耗时诊断；VGA 画质和算法不变。
- 热点 45 秒测试 1300/1300 快照有效；ToF 时龄上界中位数/P95 为 71/132 ms，读出至手机接收上界中位数 14 ms。

## 10.12.0 — 2026-09-23

- 相机与 8×8 ToF 可加入手机热点，App 自动发现并直接接收两路数据，电脑退出运行链路。
- 展示页采用石墨黑主视图，相机与测距为主体，原始热图和连接配置默认收起。
- 保留基础 ToF 算法、UNKNOWN 和回放静音；增加无线时龄、重启及失效处理。热点传输是局域网明文演示协议。

## 10.11.0 — 2026-09-22

- 最新主 App 的外设中心增加 8×8 ToF 硬件避障展示入口，电脑 USB 中转相机与测距。
- 使用基础 ToF 完整区域走廊相交判定，显示原始网格、有效支持和实时语音；回放静音，过期/断连回到 UNKNOWN。
- 这是硬件展示适配，未完成空间标定；模拟成绩不作为实物准确率。使用及边界见 [展示指南](docs/HARDWARE_OBSTACLE_DEMO.md)。

## v10.10.0 - 默认应用视觉系统更新

- 状态：当前精修后的 Compose 应用替换此前默认界面；`versionCode=38`，`versionName=10.10.0`，正式包名继续使用 `com.linnan.blindassist`，可覆盖升级旧默认 App。
- 首页、设置页、底部导航、卡片、排版和状态层级统一为同一套暖色视觉系统；提醒方式与调试记录的分组背景改为一致实色，消除半透明合成产生的矩形色块。
- 保留原有 CameraX、YOLO11n、本地处理、风险规则、语音与震动逻辑、偏好数据和实验构建隔离；本次默认晋级只涉及用户界面与版本身份，不扩大产品或安全结论。
- 默认 debug APK 已通过包名、版本、签名解析和 16KB 对齐检查；归档为 `E:\linnan\blind-assist-apk-archive\apks\BlindAssist-v10.10.0-debug-20260828-003935.apk`，SHA256 `0D12E61078246C10946EE8557BCCF8EB8A2DEE18A7EB68E9BAE78CBA0CE58309`。

## v10.9.0 - SANPO 风险事件闭环

- 补齐中英双语开源首页、真实原型截图、架构图、公共价值、贡献、安全、行为准则和 Issue/PR 模板；这些公开入口明确原型与安全认证、synthetic evidence 与真实用户证据之间的边界。
- 恢复默认分支 CI 的跨平台可配置性和治理一致性；自有 `libblindassist_vision.so` 增加 16KB ELF 对齐，四个 Android ABI 均通过静态发布门禁。该兼容性结果不替代真实 16KB 设备验证。
- 新增纯 Kotlin `RiskEventTracker`：仅跟踪 SANPO 中心走廊分割候选，首次实际反馈后阻断同一事件重复播报；通过/远离或连续 3 帧消失后清除。YOLO 默认检测与模型资产不变。
- `generic obstacle` 增加贴边长条边界形态否决，避免平行路沿泛化；紧凑中心障碍和 `stairs` 保留既有候选路径。
- benchmark 与连续序列标注新增事件阶段、事件 ID/状态、反馈抑制原因、已通过窗口与平行路沿错误提醒统计；`clone_sanpo_event_phase_evalset.py` 为现有已复核集生成不可变事件阶段克隆。固定 90 帧同设备复测仍是训练前硬门禁，尚未在本条记录中宣称通过。
- SM-S9280 90 帧复测证据：`test-artifacts.local/detector-ab-device-benchmark/20260711-205209/`。候选总 P95 `57.581ms`、已通过窗口错误提醒 `0`、报告中的平行路沿错误提醒 `0`，但 alert FP `5.6%`、逐帧 alert recall `5.6%`，推荐仍为 `do_not_replace_default_model`。随后 90 秒 CameraX 回归在 `检测中 | Detecting` 文本等待阶段超时，证据位于 `test-artifacts.local/device-regression/20260711-205421/`。

旧 SANPO v2/v3 研究记录已于 2026-08-13 [原文归档](docs/history-index.md#sanpo)。它不是发布说明，也不表示可以重启旧实验。

## v10.4.0 - SANPO Traversability v2 Oracle 第一阶段

- 状态：当前 30 帧否定集门槛通过；`versionCode=36`，`versionName=10.4.0`。
- `curb` 不再作为普通障碍框；无深度的单帧分割证据限制为 `RiskLevel.LOW / ProximityBand.MID`。
- 完整连通域增加中心重叠、底部位置和中心优先选择；mask 降至 256×256，同帧复用 mask 并复用 corridor/visited/queue 缓冲。
- SM-S9280 A/B：错误提醒率 `3.3%`、SANPO 主区域命中 `86.7%`、total P95 `65.919ms`，YOLO 指标无退化，默认模型回归通过。
- 公开正负连续序列扩展完成前保持不训练、不替换默认模型。

## v9.9.0 - 16KB 兼容、离线回放与眼镜模拟中心

- 状态：本地与 4KB Android 16 真机验证完成；`versionCode=35`，`versionName=9.9.0`。
- 16KB：三项旧 `org.tensorflow:*:2.16.1` 依赖迁移为 LiteRT `1.4.2` core/GPU/GPU API；新增 APK/AAB ELF `PT_LOAD`、`zipalign -P 16` 和 bundletool 门禁，最终 APK/AAB 的 16 个 native library 均为 16KB 对齐，AAB 为 `PAGE_ALIGNMENT_16K`。
- 运行策略：LiteRT GPU 在同设备 BlindAssist EvalSet 复跑中将提醒误报率从 `0.037` 提高到 `0.074`，因此按预案临时切换 CPU 兼容模式并保留 GPU delegate 代码与依赖。CPU 模式 100 图结果与历史基线对齐：AP50 `0.289`、关键漏报 `9`、提醒误报率 `0.037`，total P50/P95 `53/55ms`，P95 未退化。
- Replay：新增 `AssistInputSource`、`ReplayScenario`、可空 preview 的 `FrameSource` 契约和 2 FPS `ReplayFrameSource`；stop/shutdown、generation 隔离、错误单次上报和帧独立关闭均有 JVM 测试。四张 CC BY 2.0 COCO 素材只位于 debug assets，进入真实 detector→risk→feedback→overlay→session summary 链路，不伪造检测结果，不要求 CAMERA/存储/网络权限。
- 模拟中心：用全屏眼镜设备模拟中心替换占位弹窗，支持 800ms 模拟连接、82%/15% 电量、模拟断连和重置；debug 连接态可启动离线回放，release 仅展示连接、电量、来源和反馈链路模拟。中英文标题、状态、按钮和 TalkBack 说明均明确“模拟”，不新增 BLE、USB、INTERNET、定位或存储权限。
- 验证：完整 JVM、Lint、debug APK、AndroidTest APK、debug AAB、release assets 和 device-benchmark APK 构建矩阵通过；12 个 Compose 真机测试通过；模型合同、仓库卫生、release replay 排除、最终 APK/AAB 16KB 门禁和 90 秒 CameraX 回归通过。最终真机约 15 FPS，推理 P95 约 33ms。
- 边界：Samsung `SM-S9280` / Android 16 为 4KB 页设备，本轮尚未在真实 16KB Android 15/16 环境执行安装与连续推理；实际场景采集、算法调参和真实眼镜接入继续延期。签名 release 构建仍需要本机缺失的发布 keystore。
- APK：本地归档 `E:\linnan\blind-assist-apk-archive\apks\BlindAssist-v9.9.0-debug-20260710-233951.apk`；Git 里程碑 `releases/apk/BlindAssist-v9.9.0-debug-20260710-233951.apk`；大小 `55,879,856` bytes，SHA256 `53065A54A43ABF6256994CDC9E6C89F2F5680BE5BEA1FC9BDF88CAF26AA77BDD`。

## v9.4.0 - 安全语义、Session 生命周期与测试架构修复

- 状态：本地与真机验证完成；`versionCode=34`，`versionName=9.4.0`。
- 风险语义：新增 `RiskEvidenceState`，区分没有支持目标证据与支持目标未达阈值；`RiskLevel.NONE` 不再被解释为安全，中英文运行时、无障碍和预览统一改为 `持续检测中 / Monitoring` 及非承诺说明。
- 生命周期：引入单调 `SessionToken` 和 `commitIfCurrent()`，旧 detector 结果不能写入新 session 的 coordinator、反馈、统计、UI 或错误状态；停止先失效 token，shutdown 等最后 lease 结束后再关闭 CameraX executor、detector 和 feedback；新 session 重置 cooldown/fatigue。
- 工程门禁：修复卫生扩展名正则，新增 `.android-home/`、`.kotlin-home/`、`**/__pycache__/`、`work/` 规则与无 Pester 的 13 场景 smoke；CI 在一次 Gradle invocation 中覆盖 JVM、Lint、App、功能测试 APK 和 benchmark APK。
- 测试隔离：新增 `:device-benchmark` test-only 模块并迁移 `DetectorAbDeviceBenchmarkTest` 及资产任务；删除被 A/B 流程覆盖的旧 `Yolo26nDeviceBenchmarkTest`；`:app` AndroidTest 仅保留 11 个 Compose 功能测试。
- 验证：完整 JVM 测试通过；卫生 smoke 与真实工作树检查通过；一次组合 Gradle 构建 319 tasks 成功；模型合同和 APK metadata/signature 检查通过。Samsung `SM-S9280` / Android 16 上 Compose 功能测试 `11/11` 通过。BlindAssist EvalSet 100 图 Detector A/B 完整运行，YOLO26n 因中心风险召回下降、关键漏报增加和误报率翻倍而不替换 YOLO11n；MiDaS Depth-fusion 因误报与延迟显著退化而不晋级。强化后的 90 秒回归自动越过兼容提示和 onboarding、进入 CameraX，断言前台、模型就绪与无 Crash/ANR，持续产生性能帧约 85 秒。
- 后续兼容项：Android 16 系统仍提示 TFLite、image processing、TFLite GPU 和 AndroidX graphics native library 未全部满足 16KB page-size 对齐；不影响本轮 debug 真机验证，但应在后续依赖升级或发布准备中处理。
- APK：本地归档 `E:\linnan\blind-assist-apk-archive\apks\BlindAssist-v9.4.0-debug-20260710-084153.apk`；Git 里程碑 `releases/apk/BlindAssist-v9.4.0-debug-20260710-084153.apk`；大小 `47,297,084` bytes，SHA256 `E4DB467B77F9628F04E4E2CF00AC8737C5FABE95ED60AC6EF6A8ED1518E067BC`。

本文件按真实版本记录 BlindAssist 的功能演进、验证证据和可展示 APK 归档。它用于课程汇报、答辩材料整理和版本对比，不替代 `DEVELOPMENT_LOG.md` 的逐次工作记录。

## v8.9.0 - 几何、深度、运动的保守融合候选层
- 状态：已完成核心 JVM 单测与 androidTest benchmark 编译验证，`versionCode=33`，`versionName=8.9.0`。
- 主要变化：
  - 新增纯 Kotlin `ConservativeRiskFusionPolicy` / `ConservativeRiskFusionConfig`，把深度证据提升和连续帧运动提升收敛为同一个保守策略层。
  - 深度证据默认最多提升 1 档，并拒绝 FAR 到 NEAR/CRITICAL 等大跨度冲突；低置信、非深度来源、不可行动通道和非更近证据都会回退几何基线。
  - 运动趋势只在 `APPROACHING` 时最多提升 1 档，`STABLE`、`RECEDING` 和 `UNKNOWN` 不提升；侧向目标仍不能升为高风险。
  - `RiskScoreBreakdown.fusionSummary` 记录 `GEOMETRY_ONLY`、`DEPTH_PROMOTED`、`DEPTH_REJECTED_*`、`MOTION_PROMOTED` 等稳定原因，`DetectorAbDeviceBenchmarkTest` 在 JSON、per-image CSV 和 Markdown 总表中同步输出融合原因。
  - 默认 App 仍只包含 `yolo11n_fp16_320.tflite` 和 `coco_labels.txt`，不打包或启用深度候选模型；深度模型继续只进入 androidTest/benchmark 路线。
- 验证：
  - `:core:assist:test`：通过；普通沙箱首次因 Kotlin daemon / build 目录权限失败，按仓库已知限制提权重跑后通过。
  - `:app:compileDebugAndroidTestKotlin`：通过，确认 benchmark 输出改动可编译。
  - 本轮未运行完整 100 图真机 DepthFusion A/B；候选是否推广仍需同设备完整验证，默认结论不变。
## v8.8.0 - 综合风险函数与连续帧逼近风险
- 状态：已完成本地单测、lint、构建、同设备 BlindAssist EvalSet benchmark、90 秒真机回归和里程碑 APK 归档，`versionCode=32`，`versionName=8.8.0`。
- 主要变化：
  - `RiskAnalyzer` 从单帧硬阈值升级为可解释综合风险函数，输出 `riskScore` 与 `RiskScoreBreakdown`，保留 `RiskLevel`、`RiskDirection`、`ProximityBand` 和兼容用 `urgencyScore`。
  - 新增纯 Kotlin `TemporalRiskTracker`，在 `AssistEngine` 中位于 `RiskAnalyzer` 与 `RiskStabilizer` 之间，使用最近 5 帧、约 900ms 的同目标轨迹判断 `APPROACHING/STABLE/RECEDING`。
  - 逼近趋势默认使用框底部位置、面积增长、中心连续性和可选距离证据，不新增或替换模型资产；侧向目标最多保持中风险，避免把横向经过误升为高风险。
  - `DetectorAbDeviceBenchmarkTest` 兼容可选序列字段，并新增 `approachRiskRecall`、`approachFalsePositiveRate`、`approachDirectionAccuracy`、`approachCriticalMissCount`、`meanTimeToAlertFrames` 和 `approachLabeledSequenceCount`。
- 验证：
  - `.\.venv-export312\Scripts\python.exe scripts\inspect_tflite.py`：通过，默认 yolo11n 输入 `[1, 320, 320, 3] float32`，输出 `[1, 84, 2100] float32`，`assertions=passed`。
  - `:core:assist:test :core:vision:testDebugUnitTest :core:device:testDebugUnitTest :core:ui:testDebugUnitTest :feature:assist:testDebugUnitTest :app:testDebugUnitTest`：通过。
  - `:app:lintDebug :core:vision:lintDebug :core:device:lintDebug :core:ui:lintDebug :feature:assist:lintDebug`：通过。
  - `:app:assembleDebug :app:assembleDebugAndroidTest`：通过。
  - `powershell -ExecutionPolicy Bypass -File .\scripts\run_detector_ab_device_benchmark.ps1 -DatasetKind BlindAssistEvalSet -DatasetRoot test-artifacts.local\datasets\blindassist-evalset-20260527-impl`：通过，设备 `R5CX10M8Y8X`，证据目录 `test-artifacts.local/detector-ab-device-benchmark/20260612-135829`；当前旧 evalset 无序列字段，新增 approach 指标按预期为 `0`。
  - 默认 90 秒真机回归通过，证据目录 `test-artifacts.local/device-regression/20260612-140055`，冷启动 `TotalTime=836` / `WaitTime=840`。
- APK：
  - 本地归档 `E:\linnan\blind-assist-apk-archive\apks\BlindAssist-v8.8.0-debug-20260612-140333.apk`，大小 `47,288,840` bytes，SHA256 `017CF063FFD651270335DDD3033E5018C64A86A8BD78351D2F4B9C1B16D23364`。
  - 里程碑同步 `releases/apk/BlindAssist-v8.8.0-debug-20260612-140333.apk`。

## v8.3.0 - 生命周期串行化、隐私备份与英文无障碍一致性

- 状态：已完成本地单测、lint、构建、Compose 真机用例和 90 秒真机回归验证，`versionCode=31`，`versionName=8.3.0`。
- 主要变化：
  - `feature:assist` 新增 `AssistRuntimeLifecycleGate`，统一串行化相机会话、帧处理和反馈关闭边界；停止/关闭时先拒收新帧，再等待在途帧完成，最后 reset processor、关闭 detector 和 shutdown feedback。
  - `AssistFrameProcessor` 在处理前登记在途帧，stop/shutdown 后的新帧会立即关闭且不进入 detector；`AssistRuntimeEffectExecutor` 在 Start/Stop/Reset/Close 路径中按固定顺序进入 gate。
  - `CameraXFrameSource` 增加 session generation 与 lifecycle lock，late provider callback 在 stop/close/shutdown 后不会重新 bind 或触发过期 `onStarted`；`shutdown()` 继续保持幂等与 analyzer executor 有界等待。
  - `FeedbackController` 用生命周期锁串行 `applySettings`、`notify` 和 `shutdown`，shutdown 后不再触达 speech/haptic output。
  - Manifest 保留 `allowBackup=true`，新增 `dataExtractionRules` 与 `fullBackupContent`，系统备份/设备迁移只 include `sharedpref/blindassist_user_preferences.xml`，不备份帧、日志、缓存、测试证据或其他本地文件。
  - 英文模式下补齐相机返回 `Back to features`、底部导航、Profile 状态、权限/拒绝/眼镜占位弹窗，以及 Compose 测试定位的中英文兼容。
- 验证：
  - `.\.venv-export312\Scripts\python.exe scripts\inspect_tflite.py`：通过，默认 yolo11n 输入 `[1, 320, 320, 3] float32`，输出 `[1, 84, 2100] float32`，`assertions=passed`。
  - `:core:assist:test :core:vision:testDebugUnitTest :core:device:testDebugUnitTest :core:ui:testDebugUnitTest :feature:assist:testDebugUnitTest :app:testDebugUnitTest`：通过。
  - `:app:lintDebug :core:vision:lintDebug :core:device:lintDebug :core:ui:lintDebug :feature:assist:lintDebug`：通过。
  - `:app:assembleDebug :app:assembleDebugAndroidTest`：通过；期间修正 androidTest 中 `assertDoesNotExist` API 兼容、设置页测试标签和 Android 16 debug app 兼容性弹窗处理。
  - `:app:connectedDebugAndroidTest` 完整矩阵未作为通过证据：设备端历史 `DetectorAbDeviceBenchmarkTest` 在约 40 秒后进程被 signal 9 kill，UTP 报 `Process crashed`。随后按类过滤运行本轮相关 Compose instrumentation：`BlindAssistComposeTest` 与 `CameraControlPanelStandaloneTest` 共 11 个用例通过。
  - `powershell -ExecutionPolicy Bypass -File .\scripts\run_device_regression.ps1 -SampleSeconds 90`：通过，证据目录 `test-artifacts.local/device-regression/20260611-173421`。
- APK：
  - 完整本地归档 `E:\linnan\blind-assist-apk-archive\apks\BlindAssist-v8.3.0-debug-20260611-174127.apk`，大小 `47,490,277` bytes，SHA256 `26217859834CE2907288BA38939E50AEDEFFCE9A59735D53C6ACA641C414BE25`。
  - 本轮不默认提交 `releases/apk/` 里程碑 APK。

## v8.2.0 - 相机可靠性与无障碍修复

- 状态：已完成本地与真机验证，`versionCode=30`，`versionName=8.2.0`。
- 主要变化：
  - 相机关闭时清空运行时的 view-ready 状态和旧 `PreviewView` / overlay 引用，重新打开必须等待新的 `AndroidView` 创建后再绑定 CameraX，避免旧预览 surface 导致黑屏或预览不更新。
  - `CameraXFrameSource.shutdown()` 对 analyzer executor 做有界等待；`TfliteYoloDetector.detectFrame()` 与 `close()` 使用同一把生命周期锁，避免推理与 interpreter/delegate close 交叉。
  - TFLite 初始化把 labels 加载纳入同一失败路径，模型校验失败时会关闭已创建的 interpreter/delegate。
  - 相机页 `CompactAction` 不再给普通动作统一声明“已启用/未启用”；真正的 toggle 和 debug 展开态保留本地化 `stateDescription`。
  - 相机底部面板增加导航栏避让、最大高度和内部滚动，大字体与 debug 展开时仍可访问关键控件。
  - `scripts/inspect_tflite.py` 从只打印升级为断言模型存在、输入 `[1,320,320,3] float32`、输出 `[1,84,2100] float32`，CI 增加模型检查和 `:app:assembleDebugAndroidTest`。
- 验证：
  - `.\.venv-export312\Scripts\python.exe scripts\inspect_tflite.py`：通过，使用 `ai-edge-litert` 后端，输入 `[1, 320, 320, 3] float32`，输出 `[1, 84, 2100] float32`，`assertions=passed`。
  - `:core:assist:test :core:vision:testDebugUnitTest :core:device:testDebugUnitTest :core:ui:testDebugUnitTest :feature:assist:testDebugUnitTest :app:testDebugUnitTest`：通过。
  - `:app:lintDebug :core:vision:lintDebug :core:device:lintDebug :core:ui:lintDebug :feature:assist:lintDebug`：通过。
  - `:app:assembleDebug :app:assembleDebugAndroidTest`：首次因新增大字体 androidTest 缺少 Compose foundation 测试依赖失败；补充 `androidTestImplementation(libs.androidx.compose.foundation)` 后通过。
  - `:app:connectedDebugAndroidTest`：在 Samsung `SM-S9280 - 16` / serial `R5CX10M8Y8X` 上通过，7 个 Compose 仪器测试 0 failures。期间新增大字体组件测试先后暴露 `MainActivity` 已设置 content 与 `FPS` 文本匹配不唯一两个测试写法问题，修正后重跑通过。
  - `powershell -ExecutionPolicy Bypass -File .\scripts\run_device_regression.ps1 -SampleSeconds 90`：通过，证据目录 `test-artifacts.local-device-regression-20260526-231417`。
- APK：
  - 完整本地归档 `E:\linnan\blind-assist-apk-archive\apks\BlindAssist-v8.2.0-debug-20260526-215736.apk`，大小 `47,238,655` bytes，SHA256 `068F2515954F8D96D3BBE92B9D788725ED54872FBB1E54CDCE1DFEA9FC877027`。
  - 本次为 `+0.1` 小版本，未提交 Git 里程碑 APK。

## v8.1.0 - 真实使用体验 UI 升级

- 状态：已完成，`versionCode=29`，`versionName=8.1.0`。
- 主要变化：
  - 功能页改为日常辅助启动台，先展示当前行走任务、场景、提醒档位和 Care Mode 状态，再突出 `使用手机摄像头` 主入口。
  - 日常使用向导继续保留五个既有预设，不新增偏好 key、不改变场景/档位/语音/震动映射。
  - 相机页底部面板重排为主要风险状态、行动建议、场景/模式、检测/语音/震动核心开关优先；快捷调安静、调敏感、场景切换和调试信息降级到更多调整区域。
  - Care Mode 成为低干扰相机体验：放大主要指导语、提高面板对比度、隐藏快捷调节和调试入口，只保留必要控制。
  - 设置页按“界面与辅助、提醒方式、行走场景、调试与记录”分组，保留既有中英文 TalkBack 文案和 Compose testTag 契约。
  - 本轮不修改 CameraX/TFLite/风险规则/反馈策略，不新增联网、蓝牙、定位、存储或新的显示模式偏好。
- 验证：
  - `.\gradlew.bat :core:ui:testDebugUnitTest :feature:assist:testDebugUnitTest :app:testDebugUnitTest --no-daemon --console=plain`：通过。
  - `.\gradlew.bat :app:lintDebug :core:ui:lintDebug :feature:assist:lintDebug :app:assembleDebug :app:assembleDebugAndroidTest --no-daemon --console=plain`：通过。
  - `.\gradlew.bat :app:connectedDebugAndroidTest --no-daemon --console=plain`：首次因设备端旧签名包安装冲突失败，确认包状态清理后重跑通过，`SM-S9280 - 16` 上 6 个 Compose 仪器测试通过。
  - `powershell -ExecutionPolicy Bypass -File .\scripts\run_device_regression.ps1 -SampleSeconds 90`：通过，证据目录 `test-artifacts.local-device-regression-20260525-222502`，冷启动 `TotalTime: 761` / `WaitTime: 762`，设备端包信息 `versionName=8.1.0` / `versionCode=29`。
- APK：
  - `releases/apk/BlindAssist-v8.1.0-debug-20260525-222724.apk`，大小 `47,238,663` bytes，SHA256 `A48769A7A9F5233526DDD936AF40A6DB9321DBFD163E648D098D1F16576F94D8`。

## v7.6.0 - 运行时管线与发布卫生更新
- 状态：已完成，`versionCode=28`，`versionName=7.6.0`。
- 主要变化：
  - `AssistRuntimeController` 收敛为较薄的入口；帧处理、运行时效果执行、相机生命周期适配、渲染、设置/配置同步和帧管线统计拆分到更小的协作者。
  - 实时 CameraX 路径改为传递可关闭的 `VisionFrame` / `RgbaVisionFrame`，避免 analyzer 路径逐帧分配 `Bitmap` 和旋转后的 `Bitmap`。
  - `ImagePreprocessor` 可在采样旋转时直接把 RGBA 帧缓冲写入模型输入 buffer；原有 Bitmap 路径继续保留用于兼容。
  - 运行时性能日志和调试指标新增 dropped-frame rate 以及 P50/P95 推理耗时。
  - 新增真机回归、APK 归档和 APK 校验脚本；release 构建启用 R8/resource shrink，并要求本地未跟踪签名配置。
  - 历史已跟踪 `test-artifacts/` 证据复制到本地归档，并从后续 Git 跟踪中移除。
- 验证：
  - `.\.venv-export312\Scripts\python.exe scripts\inspect_tflite.py`：通过，输入 `[1, 320, 320, 3] float32`，输出 `[1, 84, 2100] float32`。
  - 完整多模块单元测试矩阵通过。
  - 完整多模块 lint 矩阵通过。
  - `:app:assembleDebug :app:assembleDebugAndroidTest` 通过。
  - 缺少 `keystore.properties` 时运行 `:app:assembleRelease`，按预期失败并给出明确的本地签名配置提示。
- APK：
  - `releases/apk/BlindAssist-v7.6.0-debug-20260525-004833.apk`, size `47,222,231` bytes, SHA256 `2DE5CE894D0C46A8D099000B6E2624DA4B102E61A0E31BE8F501252D102520DC`.

## v7.1.0 - 反馈触达与 CameraX 可靠性更新

- 状态：已完成，`versionCode=27`，`versionName=7.1.0`。
- 主要变化：
  - 反馈链路改为真实触达语义：只有 TTS 或震动输出被系统 API 接受后才返回 `TRIGGERED`，否则返回 `FEEDBACK_UNAVAILABLE` 且不写入冷却/疲劳记录。
  - `core:device` 新增 library manifest 声明 `VIBRATE`，震动实现固定使用 minSdk 26+ 的 `VibrationEffect` 路径，修复多模块 lint 对权限契约的漏检/误报。
  - CameraX analyzer 和 frame processing 异常统一走 `CameraSourceFailed`，进入错误态后停止相机、清空 overlay 并重置会话；runtime 配置改为 atomic 快照，单帧处理使用同一份配置。
  - TTS、震动、CameraX 和 TFLite 可恢复路径会重新抛出 `VirtualMachineError`、`ThreadDeath` 和 `LinkageError` 等 fatal 错误，避免把严重运行时问题吞掉。
  - TFLite YOLO 输出解析拆出可测 helper，并新增 golden JVM 测试覆盖 confidence threshold、label mapping、letterbox 坐标回映射和 same-class NMS。
  - README、CI lint 矩阵和 APK 归档材料同步到多模块验证方式。
- 验证：
  - `.\gradlew.bat :core:assist:test :core:device:testDebugUnitTest :core:vision:testDebugUnitTest :feature:assist:testDebugUnitTest --no-daemon --offline --console=plain`：通过。
  - 完整显式多模块单测、显式多模块 lint、debug/androidTest APK 构建和模型检查均通过；设备端 `connectedDebugAndroidTest` 未运行，因为 `adb devices` 当前无在线设备。
- APK：
  - `releases/apk/BlindAssist-v7.1.0-debug-20260524-162936.apk`，大小 `47,205,843` bytes，SHA256 `5ADA5DC82A71AABDA3438C76CA7E7AA9341C15FDD11308C2861E9695AD75F323`。

## v6.9.0 - 完整多模块架构迁移

- 状态：已完成，`versionCode=25`，`versionName=6.9.0`。
- 主要变化：
  - 将项目从单 `:app` 模块拆分为 `:app`、`:feature:assist`、`:core:assist`、`:core:vision`、`:core:device` 和 `:core:ui`。
  - `:core:assist` 保持纯 Kotlin，承载模型、提醒档位、风险规则、会话编排、定位文案、日常模式和反馈规划契约。
  - `:core:vision` 承载 TFLite YOLO 检测器和图像预处理；`:core:device` 承载 CameraX、ImageProxy 转换、SharedPreferences 偏好和 Android TTS/震动反馈；`:core:ui` 承载 Compose 页面、UI 状态、guidance/summary mapper 和 overlay。
  - `:feature:assist` 承载 Hilt ViewModel、runtime 状态机/controller/config applier 和运行期依赖模块；`:app` 保留启动入口、manifest、资源、模型 assets 和 APK 配置。
  - 本轮为零用户可见行为迁移：UI 流程、权限、YOLO 模型路径、CameraX/TFLite 链路、风险阈值、SharedPreferences key、隐私边界、Room/DataStore、联网、蓝牙和存储行为均保持不变。
- 验证：
  - `.\gradlew.bat :core:assist:test --no-daemon`：通过。
  - `.\gradlew.bat :core:vision:testDebugUnitTest :core:device:testDebugUnitTest :core:ui:testDebugUnitTest :feature:assist:testDebugUnitTest --no-daemon`：通过。
  - `.\gradlew.bat :app:testDebugUnitTest :app:lintDebug :app:assembleDebug --no-daemon`：通过，生成 debug APK。
  - 首次新增 Android library plugin marker 和 AndroidX transitive dependency 时，普通沙箱因网络权限受限失败；随后按仓库已知沙箱限制提权解析依赖后继续验证。
- APK：
  - `releases/apk/BlindAssist-v6.9.0-debug-20260522-204908.apk`，大小 `47,205,843` bytes。

## v6.4.0 - Runtime 状态机与 Hilt 依赖拆分

- 状态：已完成，`versionCode=24`，`versionName=6.4.0`。
- 主要变化：
  - 接入 Hilt：新增 `@HiltAndroidApp` Application，`MainActivity` 改为 `@AndroidEntryPoint`，`BlindAssistViewModel` 改为 `@HiltViewModel`，由 Hilt 提供偏好、反馈、检测器、会话编排和相机源工厂依赖。
  - 新增纯 Kotlin `AssistRuntimeStateMachine`，集中管理 Idle、权限说明、权限请求、启动中、运行中、检测暂停、权限拒绝和错误状态；`AssistRuntimeController` 退为 effect executor。
  - 新增 `AssistRuntimeConfig` 和 `RuntimeConfigApplier`，把反馈开关、Care Mode、提醒档位、场景、语音风格、震动强度、语言和日常模式收敛成单一 runtime 配置快照。
  - 相机页补强状态反馈：相机启动中、模型不可用、检测已暂停、权限拒绝和启动失败都有明确 guidance；主视觉结构、模型、风险阈值、权限集合、SharedPreferences key、Room/DataStore、联网、蓝牙、存储和单模块结构保持不变。
  - Hilt 使用 `2.55` 而不是原计划的 `2.59.2`，因为 `2.59.2` Gradle 插件要求 AGP 9+，当前项目仍保持 AGP `8.7.3` 以避免扩大迁移范围。
- 验证：
  - 已运行 `.\gradlew.bat :app:testDebugUnitTest --no-daemon`，JVM 单元测试通过。
  - 已运行 `.\gradlew.bat :app:lintDebug :app:assembleDebug --no-daemon`，构建成功，lint 结果为 `0 errors, 15 warnings`。
  - 新增 JVM 测试覆盖 runtime 状态机的权限、视图晚到、检测暂停/恢复、启动失败、关闭相机和模型不可用路径，以及 runtime 配置的日常模式、快捷模式、自定义回退和语言/反馈开关同步。
- APK：
  - `app/build/outputs/apk/debug/app-debug.apk`，大小 `47,205,607` bytes。

## v5.9.0 - 测试稳定性与相机调试控件修复

- 状态：已完成，`versionCode=23`，`versionName=5.9.0`。
- 主要变化：
  - 修复 v5.8.0 真机完整测试中发现的相机页 `展开调试信息` ADB 点击不稳定问题：调试开关改用与其他相机控制一致的 `CompactAction` 按钮，位置上移到 Care Mode 和场景切换之前，并暴露明确的 `展开相机调试信息` / `收起相机调试信息` content description。
  - 修复设备端 Compose 测试在相机路径上的等待条件：测试现在显式授予相机权限，识别文本和 content description，打开相机前重置为 通用日常，避免 Care Mode 隐藏 Debug 控件，并在相机路径用例结束后关闭相机页。
  - 本轮不修改 YOLO 模型、CameraX/TFLite 推理链路、风险阈值、权限、联网、蓝牙、存储、Hilt、多模块、Room 或 DataStore。
- 验证：
  - 已按本仓库已知 Gradle 沙箱限制直接提权运行 `:app:testDebugUnitTest :app:assembleDebug --no-daemon`，构建成功。
  - JVM 单元测试结果：105 tests，0 failures，0 errors，0 skipped。
  - 已按本仓库已知 Gradle/设备测试沙箱限制直接提权运行 `:app:connectedDebugAndroidTest --no-daemon`，在 `SM-S9280 - 16` 上完成 6 个 Compose 仪器测试，0 failures，0 errors，0 skipped。
  - 已安装 v5.9.0 debug APK 到 `SM-S9280`，包信息核对为 `versionCode=23`、`versionName=5.9.0`，冷启动返回 `Status: ok`、`LaunchState: COLD`、`TotalTime: 676`。
  - 已用 ADB/UIAutomator 复测相机页 Debug 开关：点击 `展开相机调试信息` 后 UI 变为 `收起相机调试信息`，确认修复 v5.8.0 中的可点击性问题。
- APK：
  - `releases/apk/BlindAssist-v5.9.0-debug-20260519-174352.apk`

## v5.8.0 - 日常使用向导与一键模式

- 状态：已完成，`versionCode=22`，`versionName=5.8.0`。
- 主要变化：
  - Features 页新增日常使用向导，提供 通用日常、室内慢行、走廊通行、密集区域、户外慢行 五个日常预设。
  - 预设只映射到现有本地偏好：使用场景、提醒档位、语音风格、震动强度和 Care Mode；不新增单独模式持久化 key，手动调整后的组合显示为 自定义 / Custom。
  - 相机页显示当前日常模式，并将原来的提醒档位循环按钮改为 调安静 / 调敏感 两个明确快捷操作；两者保留当前场景，只调整提醒强度组合。
  - 新增中英文文案、TalkBack action-oriented content description、48dp+ 触控目标和 Compose 测试覆盖。
  - 本轮不修改 YOLO 模型、CameraX/TFLite 链路、风险阈值、权限、联网、蓝牙、存储、Hilt、多模块、Room 或 DataStore。
- 验证：
  - 已按本仓库已知 Gradle 沙箱限制直接提权运行 `:app:testDebugUnitTest :app:assembleDebug --no-daemon`，命令退出码为 0。
  - JVM 单元测试结果：105 tests，0 failures，0 errors，0 skipped。
  - debug APK 已安装到 `SM-S9280`，包信息核对为 `versionCode=22`、`versionName=5.8.0`，冷启动命令返回 `Status: ok`、`LaunchState: COLD`、`TotalTime: 679`。
  - `connectedDebugAndroidTest` 未执行：设备在线且重复 wireless ADB serial 已断开，但窗口状态仍为 `mDreamingLockscreen=true`、焦点在 `NotificationShade`，不适合运行 Compose 仪器测试。
- APK：
  - `releases/apk/BlindAssist-v5.8.0-debug-20260519-120747.apk`

## v5.3.0 - TalkBack、大字体与中英文切换

- 状态：已完成，`versionCode=21`，`versionName=5.3.0`。
- 主要变化：
  - 新增持久化 `AppLanguage` 偏好，设置页提供 `中文` / `English` App 内语言切换，默认仍为中文。
  - 核心体验文案支持中英文：语音提醒模板、提醒档位、使用场景、语音风格、震动强度、相机状态、风险解释、现场测试摘要和 TalkBack 语义。
  - `FeedbackController` 根据 App 内语言切换 TTS locale，中文使用 `Locale.CHINA`，英文使用 `Locale.US`。
  - 设置页选择器改为更适合大字体的 48dp+ 全宽控件，并补强 state description、action-oriented content description 和 heading 语义。
  - 本轮不修改 YOLO 模型、风险阈值、场景策略、权限、联网、蓝牙、存储、Hilt、多模块、Room 或 DataStore。
- 验证：
  - 已按本仓库已知 Gradle 沙箱限制直接提权运行 `:app:testDebugUnitTest :app:assembleDebug --no-daemon`，构建和 JVM 单元测试通过。
  - 首次 `connectedDebugAndroidTest` 在 `SM-S9280` wireless ADB 设备在线时尝试执行，但由于重复 mDNS serial / UTP 状态卡住，在约 184 秒后超时。
  - 随后断开重复的 `(2)` wireless ADB serial，只保留 `adb-R5CX10M8Y8X-nkVxqz._adb-tls-connect._tcp`，安装 v5.3.0 APK 到 `SM-S9280`，包信息核对为 `versionCode=21`、`versionName=5.3.0`，应用冷启动成功。
  - 设置 `ANDROID_SERIAL` 后重跑 `:app:connectedDebugAndroidTest --no-daemon`，在 `SM-S9280 - 16` 上完成 5 个 Compose 仪器测试，0 skipped，0 failed，`BUILD SUCCESSFUL in 45s`。
- APK：
  - `releases/apk/BlindAssist-v5.3.0-debug-20260519-113731.apk`

## v4.8.0 - 单模块质量升级

- 状态：已完成，`versionCode=20`，`versionName=4.8.0`。
- 主要变化：
  - 保持单模块、原生 Android/Kotlin、CameraX、TFLite、Compose 和 SharedPreferences，不引入 Hilt、多模块、新权限、联网、蓝牙、定位、Room 或 DataStore。
  - 新增 `ObjectDetector`、`DetectorFrameResult`、`FrameSource`、`CameraXFrameSource`、`AssistSessionCoordinator`、`FpsTracker`、`CameraGuidanceMapper` 和 `FieldTestSummaryMapper`，把检测输出、相机取流、会话编排、FPS 统计和 UI 状态映射从 `MainActivity` 中拆出。
  - `MainActivity` 缩减为生命周期、权限、Compose 绑定和用户设置转发入口；v4.3.0 移除 App 内展示中心的主界面形态继续保留。
  - 新增 JVM 测试覆盖会话编排、FPS 统计、风险指导 UI 映射和现场测试摘要映射。
- 验证：
  - `:app:testDebugUnitTest` 和 `:app:assembleDebug` 构建验证通过。
  - `connectedDebugAndroidTest` 已尝试两次：mDNS serial 未被 Gradle 识别，普通 Wi-Fi serial 随后变为 `offline`，因此本轮未获得仪器测试通过结果。
- APK：
  - `releases/apk/BlindAssist-v4.8.0-debug-20260519-005155.apk`

## v4.3.0 - 移除项目展示中心

- 状态：已完成，`versionCode=19`，`versionName=4.3.0`。
- 主要变化：
  - 暂时移除 Features 页里的 App 内“项目展示中心”，减少当前主界面的展示包装。
  - Features 页保留 `使用手机摄像头`、`连接眼镜设备` 占位、安全边界和模型/版本状态。
  - 新手引导回放继续保留在 Settings 页，课堂/答辩材料继续保留在 `README.md`、`CHANGELOG.md`、`DEMO_GUIDE.md` 和 APK 归档中。
  - 本轮不修改 CameraX/TFLite 检测链路、场景化提醒策略、权限、联网、蓝牙、存储或架构形态。
- 验证：
  - `:app:testDebugUnitTest`、`:app:assembleDebug` 和 `:app:assembleDebugAndroidTest` 构建验证通过。
  - debug APK 已安装到 `SM-S9280`，包信息核对为 `versionCode=19`、`versionName=4.3.0`。
  - Compose 仪器测试删除展示中心专项覆盖，保留底部导航、手机摄像头入口、设置反馈控件和相机页场景/风险解释区域覆盖。
- APK：
  - `releases/apk/BlindAssist-v4.3.0-debug-20260519-003109.apk`

## v4.2.0 - 场景化提醒与风险解释

- 状态：已完成，`versionCode=18`，`versionName=4.2.0`。
- 主要变化：
  - 新增手动 `使用场景` 偏好：通用、室内慢行、走廊通行、密集区域、户外慢行。
  - 通用场景保持 v4.1.0 提醒行为；其他场景只调整规则层的中风险确认、提醒保持、近距冷却和震动时长。
  - 相机控制面板显示当前场景和最近风险解释，说明已触发、未稳定、距离较远、冷却中、提醒保持或暂无可反馈风险等原因。
  - 现场测试摘要追加当前场景和最近解释；Care Mode 下保留简短解释，不暴露性能调试细节。
  - 本轮不新增自动场景识别、联网、定位、蓝牙、存储权限、模型变更或大型架构框架。
- 验证：
  - `:app:testDebugUnitTest` 和 `:app:assembleDebug` 构建验证通过。
  - debug APK 已安装到 `SM-S9280`，包信息核对为 `versionCode=18`、`versionName=4.2.0`。
  - Compose 仪器测试增加使用场景选择和相机页解释区域覆盖；本轮 `connectedDebugAndroidTest` 已尝试执行，但设备处于锁屏/Bouncer 状态，报告 `No compose hierarchies found in the app`，未作为通过证据。
- APK：
  - `releases/apk/BlindAssist-v4.2.0-debug-20260519-000200.apk`

## v4.1.0 - 展示交付加强

- 状态：已完成，`versionCode=17`，`versionName=4.1.0`。
- 主要变化：
  - 新增 App 内“项目展示中心”，集中说明本地识别、语音/震动提醒、现场测试摘要和原型安全边界。
  - 展示中心提供“开始演示”和“查看引导”操作，复用现有手机摄像头权限说明与新手引导流程。
  - 新增 `DEMO_GUIDE.md`，整理课堂/答辩演示脚本、环境准备、无设备 fallback、隐私与安全边界。
  - 扩展 Compose 仪器测试，覆盖底部导航、展示中心、相机演示入口和新手引导入口。
- 验证：
  - `:app:testDebugUnitTest`、`:app:assembleDebug` 和 `:app:assembleDebugAndroidTest` 构建验证通过。
  - 重新连接设备后，`connectedDebugAndroidTest` 已在 `SM-S9280 - 16` 上完成 4 个 Compose 仪器测试并通过。
  - debug APK 已安装到 `SM-S9280`，包信息核对为 `versionCode=17`、`versionName=4.1.0`。
- APK：
  - `releases/apk/BlindAssist-v4.1.0-debug-20260518-231542.apk`

## v3.6.0 - 日常使用体验增强

- 主要变化：
  - 新增语音风格：简短、标准、详细。
  - 新增震动强度：轻柔、标准、强。
  - 新增非迫近近距提醒疲劳控制，减少连续提醒打扰。
  - Overlay 检测框增加显示层平滑，风险规则近距阈值略收紧。
  - 新增并修复最小 Compose 仪器测试宿主。
- 验证：
  - JVM 单元测试、debug APK 构建、`connectedDebugAndroidTest` 和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v3.6.0-debug-20260518-214947.apk`

## v3.5.0 - ViewModel 与 StateFlow 轻量状态拆分

- 主要变化：
  - Compose 可观察状态集中到 `BlindAssistViewModel`，通过只读 `StateFlow` 暴露。
  - `MainActivity` 保留 CameraX、权限、TFLite、反馈控制和生命周期边界。
- 验证：
  - JVM 单元测试、debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v3.5.0-debug-20260518-193819.apk`

## v3.4.0 - 现场测试摘要与无障碍语义

- 主要变化：
  - 新增内存态现场测试摘要，展示运行时长、风险次数、提醒次数、FPS、推理耗时和当前提醒档位。
  - 设置页、相机控制区和摘要标题补充更自然的 TalkBack 语义。
- 验证：
  - JVM 单元测试、debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v3.4.0-debug-20260518-192333.apk`

## v3.3.0 - 首次使用引导与相机权限说明

- 主要变化：
  - 新增三页新手引导，说明手机摄像头本地识别、语音/震动提醒和原型安全边界。
  - 相机权限请求前增加应用内解释，说明不上传、不联网、不保存视频。
- 验证：
  - JVM 单元测试和 debug APK 构建通过；该轮手机安装因 ADB 无设备未完成。
- APK：
  - `releases/apk/BlindAssist-v3.3.0-debug-20260518-154943.apk`

## v3.2.0 - 相机返回路径与个人主页精简

- 主要变化：
  - 相机沉浸页支持系统返回手势，统一关闭相机并回到主界面。
  - 个人主页移除展示说明卡，保留用户、设备、版本和偏好状态。
- 验证：
  - JVM 单元测试、debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v3.2.0-debug-20260518-152635.apk`

## v3.1.0 - Compose 应用壳层与界面革新

- 主要变化：
  - 引入 Compose + Material 3 主壳、品牌启动页、底部导航、功能页、个人主页、设置页和沉浸式相机子页。
  - 保留原有 CameraX、TFLite、风险分析、提醒档位、语音和震动链路。
- 验证：
  - JVM 单元测试、debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v3.1.0-debug-20260518-151146.apk`

## v2.6.0 - 显示可信度打磨

- 主要变化：
  - 区分当前帧检测和短暂保持提醒。
  - 默认用户文案隐藏数值 urgency，调试信息保留详细指标。
  - 中心区域改为观察参考区，避免误解为真实检测框。
- 验证：
  - debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v2.6.0-debug-71f921d-current.apk`

## v2.5.0 - 现场可测助行体验

- 主要变化：
  - 新增纯 Kotlin `AssistEngine` 和 `SessionTrace`，把检测结果、风险分析、稳定策略和反馈决策串成可测试会话层。
  - 调试区显示最近会话摘要，近处和迫近语音更偏行动提示。
- 验证：
  - JVM 单元测试、debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v2.5.0-debug-e803d1f-rebuilt.apk`

## v2.0.0 - 提醒档位与 CameraX API 更新

- 主要变化：
  - 新增 Quiet、Standard、Sensitive 三档提醒策略。
  - 风险稳定、语音冷却、震动时长随档位调整。
  - CameraX 分析分辨率迁移到 `ResolutionSelector`。
- 验证：
  - JVM 单元测试、debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v2.0.0-debug-52a0c93-rebuilt.apk`

## v1.5.0 - 用户偏好持久化

- 主要变化：
  - 持久化语音提醒、震动提醒和关怀模式。
  - 检测开关保持 session-only，每次启动默认开启。
- 验证：
  - JVM 单元测试、debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v1.5.0-debug-f6b6d5e-rebuilt.apk`

## v1.4.0 - 相机画面填充与覆盖层映射

- 主要变化：
  - 预览画面改为填满屏幕，减少顶部黑边。
  - Overlay 坐标映射对齐填充裁剪后的预览。
- 验证：
  - debug APK 构建通过。
- APK：
  - `releases/apk/BlindAssist-v1.4.0-debug-f96c6f7-rebuilt.apk`

## v1.3.0 - 相机界面重设计

- 主要变化：
  - 新增品牌/状态头部、风险徽章、两行控制区和关怀模式。
  - 关怀模式放大指导语、提高对比度并隐藏调试细节。
- 验证：
  - debug APK 构建通过。
- APK：
  - `releases/apk/BlindAssist-v1.3.0-debug-e29b99a-rebuilt.apk`

## v0.8.0 - 实时界面交互升级

- 主要变化：
  - 分离主风险状态、控制开关和可折叠调试信息。
  - 改善检测、语音、震动开关的可访问描述。
- 验证：
  - debug APK 构建通过。
- APK：
  - `releases/apk/BlindAssist-v0.8.0-debug-4bf9ad2-rebuilt.apk`

## v0.7.0 - 相对距离风险提醒

- 主要变化：
  - 新增 FAR、MID、NEAR、CRITICAL 相对距离分层和 urgency score。
  - FAR/MID 主要用于视觉状态，NEAR/CRITICAL 才进入语音和震动提醒路径。
- 验证：
  - JVM 单元测试、debug APK 构建和手机安装均通过。
- APK：
  - `releases/apk/BlindAssist-v0.7.0-debug-d948f6b-rebuilt.apk`

## v0.2.0 - 风险提醒稳定化

- 主要变化：
  - 新增 `RiskStabilizer`，高风险单帧确认，中风险需要连续帧确认。
  - 短暂漏检时保持已确认提醒，减少语音/震动抖动。
- 验证：
  - JVM 单元测试和 debug APK 构建通过。
- APK：
  - `releases/apk/BlindAssist-v0.2.0-debug-fb937da-rebuilt.apk`

## v0.1.0 - 第一版本地检测原型

- 主要变化：
  - CameraX 获取实时摄像头画面。
  - 本地加载 YOLO11n TFLite 模型，解析检测框并绘制 overlay。
  - 初版规则层生成助盲避障提醒。
- 验证：
  - debug APK 构建通过。
- APK：
  - `releases/apk/BlindAssist-v0.1.0-debug-958d5a9-rebuilt.apk`
