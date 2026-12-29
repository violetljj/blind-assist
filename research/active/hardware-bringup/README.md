# 眼镜硬件：连接、录制和回放

AtomS3R-M12 拍彩色画面，板上的 BMI270 记录姿态；XIAO ESP32-S3 连接 ToF 传感器，测量前方各区域的距离。两块板通过 Wi-Fi 直接把数据发给手机。**日常演示和录制不需要电脑中转。**

| 想做什么 | 从这里开始 |
| --- | --- |
| 无硬件仿真、复查异常回波 | [预触 2 · 无界面引擎 / Python / CLI](pretouch/walk/README.md) · [dToF 物理边界](pretouch/walk/TOF.md) · [速度与一致性](pretouch/walk/RESULTS.md) |
| 复核最初的单杆假设 | [预触 1 · 离线 3D 仿真台](pretouch/README.md) · [480 对合成轨迹的结果与反例](pretouch/RESULTS.md) |
| 看横杆、玻璃门、空走廊什么时候提醒 | [9 段眼镜回放与另外两组对照](THREE_SCENES_20261213.md) · [用同一趟数据比较提醒](../../../docs/HARDWARE_OBSTACLE_DEMO.md#同一趟基础测距和融合各会提醒几次) |
| 用已配好的眼镜 | [手机采集与导出](../../../docs/PHONE_DATA_CAPTURE.md) · [基础提醒和融合演示](../../../docs/HARDWARE_OBSTACLE_DEMO.md) |
| 换热点、排查断线 | [双网络配置与手机采集](#双网络配置与手机采集) · [热点切换实测](HOTSPOT_PRIORITY_20261013.md) |
| 在电脑上看实时数据 | [硬件观测台](DASHBOARD.md) · [M3 台架演示](CNH_M3_LIVE_DEMO_20261010.md) · [USB 采集与离线检查](#采集与离线检查) |
| 准备新板子 | [环境准备](#环境准备不需要接硬件) · [固件与接线](#固件与接线) · [官方手册和原理图](references/README.md) |
| 比较两种深度模型 | [当前结论](CURRENT.md) · [方向 A 与原方案](#方向-a-与原方案) · [哪些改法没有采用](#哪些改法没有采用) |
| 用新头戴录像检验旧版本 | [v1、v2、v3、v6 录制和评测步骤](FROZEN_FUSION_EVAL_RUNBOOK.md) · [逐次运行记录](RUNS.md) |

## 双网络配置与手机采集

两块板都配好网络后，手机打开“数据采集”，点“自动寻找设备”。每种设备只找到一台时可分别填入地址，也能手动输入。先关闭电脑上占用 H3 的预览或采集程序，**H3 一次只接一个 TCP 客户端**。

| 看到的现象 | 先检查什么 |
| --- | --- |
| 搜不到设备 | 两块板和手机是否在同一网络？切网后重新搜索，旧 IP 可能已经变了。设备发现用 UDP 3334，状态接口是 HTTP 80 的 `/api/status`。 |
| 能搜到，却不能开始录 | 等待 Atom 画面（HTTP 81）、H3 距离（TCP 3335）和 BMI270 姿态（TCP 3336）各自就绪。旧版 Atom 即使能广播地址，也不一定会发姿态。不录姿态时，开始前关闭“同时记录 IMU”。 |
| 录制时某一路显示“暂无新数据” | 超过 2 秒没更新会提示等待，录制继续，缺失期间不会补采。超过 8 秒、连接明确断开、退回首页或切到后台，会结束本段并保留已有记录。恢复后手动开新段。 |
| H3 收数变慢或断开 | [H3 固件](firmware/tof_cnh_h3_wifi/tof_cnh_h3_wifi.ino)只发送当前一行数据。整行满 5 秒还没发完，或连续 2 秒发不出去，就会断开。查 `/api/cnh` 的 `tcp_diagnostics`；5 Hz 是配置值，实际频率按保存的时间戳计算。 |

以上是当前[手机采集逻辑](../../../core/device/src/main/java/com/linnan/blindassist/capture/PhoneCaptureController.kt)和配套固件的行为。[旧版无线协议](WIRELESS_PROTOCOL.md)里的 **UDP** 3335 属于 `tof_wifi`，不是 H3 的 **TCP** 数据流。局域网数据没有应用层加密和认证。

### 给已有 Wi-Fi 固件添加手机热点

先确认两块板都支持双网络。准备好[本地环境](#环境准备不需要接硬件)后，通过 USB 逐板配置。下面只写 ToF 板槽位 1（会替换该槽位旧配置），保留原局域网的槽位 0。把示例名称换成 Windows 已保存的 WLAN 配置名及实际热点名，密码不写进命令。

```powershell
$py = 'artifacts.local/hardware-bringup/venv/Scripts/python.exe'
& $py research/active/hardware-bringup/host/provision_wifi.py `
  --port '<已核对的 ToF 串口>' --password-profile 'ExamplePhoneHotspot' `
  --ssid 'ExamplePhoneHotspot' --slot 1
```

给 Atom 配置时换成它自己的串口，并加 `--usb-otg`。`configured` 只说明凭据已保存；看 `connected` 返回的实际网络，确认两块板各自连到了哪里。

- 开机或掉线后先试手机热点，单次连接最多 12 秒，再试原局域网。
- 已连原局域网时，空闲才会扫描并切向热点。当前固件在传输中不主动切网；真正掉线仍会中断。
- 维护时可通过 USB 串口发送 `WIFI_RETRY\n` 主动重连，不改密码，也不重置传感器序号。该命令不是重启，App 设置页和 HTTP 都不提供此操作。见[网络实现](firmware/demo_wifi.h)和[部署记录](../../../DEVELOPMENT_LOG.md)。

## Atom BMI270 姿态

BMI270 按 100 Hz 配置，输出六轴原始值、重力和姿态。ZIP 中 `imu.raw.jsonl` 保留原始记录，包括启动信息、坏包和不完整的尾包；`imu.index.jsonl` 记录解析结果。原始记录数不等于有效样本数。

- **按手机收到数据的时间配对。** 每帧 ToF 只关联此前 100 毫秒内最近的 IMU 样本，保存索引引用和时间差 `imu_minus_tof_ns`；找不到就留空。两块板的时钟独立，这不能证明曝光同步。
- **手机保留的是传感器自己的坐标轴。** `BMI270_NATIVE_NOT_TOF_OPTICAL` 表示还没转到 ToF 光轴坐标。做投影前需按实际安装位置和角度换算。电脑端的最近邻配对另见[主机接入说明](ATOM_IMU_HOST.md)。

[IMU 接入与实测](ATOM_IMU_PITCH_20261012.md)记录了原始 Flash 备份、I²C 冲突修复、静止与并行采集、俯角对照和手机三路记录。

## 方向 A 与原方案

| 想核对什么 | 记录 |
| --- | --- |
| RGB 和 ToF 各补什么 | [ADT 视场对比](ADT_RGB_VS_TOF_FOV_DEV_20261117.md) · [头戴数据来源](HEADWORN_DATA_SURVEY_20261117.md)。在这些对照里，相机覆盖更宽，ToF 主要用来把估计距离校正到米。 |
| 方向 A 怎么得到距离 | [用 ToF 校正](DIRECTION_A1_TOF_SCALED_METRIC_DEV_20261117.md) → [ToF 不够时用地面](DIRECTION_A2_OUTDOOR_SCALE_FALLBACK_20261117.md) → [手机输入分辨率](DIRECTION_A3_PHONE_RESOLUTION_20261117.md) |
| 户外改善，为什么没直接替换默认模型 | [SANPO 胸前对照](DIRECTION_A_CONFIRM_SANPO_CHEST_20261117.md) · [ADT 室内复查](DIRECTION_A_INDOOR_ADT_DEV_20261118.md) · [评测规则和复现入口](evalkit/EVALKIT.md) |
| 手机装的是什么、耗时多少 | [App 接入与旧录像回放](DIRECTION_A_APP_INTEGRATION_20261118.md)。Atom 专用 UniDepth-V2-S 输入为 658×490（高×宽），换镜头要重新导出。S24 Ultra 演示包在一段用地面校正的录像上，深度处理和计算距离的中位耗时分别为 130 和 16 毫秒。 |
| 为什么保留 v6 | [ADT 对照](ADT_EVAL_RESULT_20261013.md)用模拟 ToF，按帧分别统计头部和身体区域。v3 换 v6，误报从 219/2,831 减至 168/2,831，1.5 米内检出也从 5,527/6,804 降至 5,482/6,804。 |
| 之前怎么处理安装角和噪声 | [ToF 倾角模拟](ADT_TOF_AIM_BACKBONE_DEV_20261013.md) · [俯角、地面与噪声](REAL_POSE_FLOOR_NOISE_DR_DEV_20261012.md) · [十月总结](STAGE_SUMMARY_20261013.md) · [CNH 模拟配置](../dtr-r0/nearfield/CNH_SIM_DEFAULT_CANDIDATE.json) |

## 哪些改法没有采用

- **走过横管后还在报。** 删除历史画面中估得过近的点，或把它们的权重降到原来的 25%–90%，都没能同时消掉回程两帧报警、保住去程真横管的连续报警。保留原 D8 判断模型。[HoloSet 横管](HOLOSET_TUBE_PASSAGE_DEV_20261118.md) · [素墙对照](REAL_WALL_DATA_DEV_20261118.md)
- **过滤地面也会漏掉低矮障碍。** 过滤后，户外 94 帧地面误报中消掉了 57 帧，但只出现低矮障碍的 28 帧里，检出也从 25 帧降至 22 帧。只作对照。[侧墙排查](SIDEWALL_ATTRIBUTION_DEV_20261118.md) · [地面过滤](GROUND_ALERT_FILTER_DEV_20261118.md)
- **挡轮块能不能更早报？** 新录像里的 3 根挡块，直接把高度门槛降到 5 厘米，或再加上边缘判断，两种方法对每根挡块都在同一帧首次报警。还不能说换个停车场也能提前提醒。走近后能否持续提醒是另一个问题，保留[两处停车场的验证方案](SHALLOW_RETENTION_CAPTURE_20261118.md)。[5–15 厘米低障对比](SHALLOW_ALERTS_DEV_20261118.md) · [首报时间](SHALLOW_EDGE_LEAD_20261118.md) · [近处是否还报](SHALLOW_RETENTION_20261118.md)
- **怎样判断已经转过弯了？** 在 Mobilio 留出的 10 人、640 次转向中，相比预先选好的对照，新规则多了 20 次正确确认，也多了 23 次错误确认，未达到“不增加误确认”的要求。保留原 0.2 秒常速外推作回放对照。在 ADVIO 的 32 段轨迹回放中，加上位置补偿也没能挽回漏报；缺少另一批逐次指令的时间戳，真实指令复现未运行（`NOT_RUN`）。[转向对照与复现脚本](MOBILIO_TURN_CONFIRMATION_20261117.md)

**悬挑物的结果要分开看。** 在 Oxford Spires 实拍背景里插入模拟障碍，补上支架和阴影后，D8 从检出 17/24 段变为 21/24 段。拆开比较，主要差别来自支架。这只说明合成方式会影响结果，不能当作实拍悬挑物的检出率。[插入实验](SPIRES_INSERT_V2_DEV_20261117.md) · [拆分支架与阴影](SPIRES_INSERT_ABLATION_DEV_20261117.md)

## 环境准备（不需要接硬件）

在仓库根目录用 PowerShell 7 运行。需要 Python 3.10+、Arduino CLI、已安装的 m5stack ESP32 core 3.3.8，以及 OA-5_6(VL53L7_8CX) 驱动资料包。`artifacts.local/` 应已按[本地产物说明](../../../docs/LOCAL_ARTIFACTS.md)配置好。

```powershell
pwsh -File research/active/hardware-bringup/prepare.ps1 `
  -VendorPackage '<资料包目录>' -ArduinoCli '<arduino-cli.exe>' `
  -ArduinoData '<包含 packages 的 Arduino 数据目录>' `
  -Python '<python.exe>' -InstallDependencies
```

[准备脚本](prepare.ps1)会核对 [驱动校验值](vendor-lock.json)，在 `artifacts.local/hardware-bringup/` 下写配置并创建虚拟环境，不改全局 Python 包。第三方驱动源码、编译产物和设备备份不提交到仓库。

[编译脚本](build.ps1)只编译，不开串口、不刷板。从下列示例里选所需的固件，编译结果在 `artifacts.local/hardware-bringup/build/<固件名>/`。

```powershell
# 手机 Wi-Fi：H3 和 Atom。后者复现已测相机驱动的构建选项。
pwsh -File research/active/hardware-bringup/build.ps1 -Sketch tof_cnh_h3_wifi
pwsh -File research/active/hardware-bringup/build.ps1 -Sketch atom_wifi -AtomTcpSendBufferBytes 32768 -AtomCameraEarlyEoi

# 电脑 USB：探测、普通测距、4×4 直方图、诊断、H3、相机
pwsh -File research/active/hardware-bringup/build.ps1 -Sketch i2c_probe
pwsh -File research/active/hardware-bringup/build.ps1 -Sketch tof_reader
pwsh -File research/active/hardware-bringup/build.ps1 -Sketch tof_cnh
pwsh -File research/active/hardware-bringup/build.ps1 -Sketch tof_cnh_diag
pwsh -File research/active/hardware-bringup/build.ps1 -Sketch tof_cnh_h3
pwsh -File research/active/hardware-bringup/build.ps1 -Sketch atom_camera
```

## 固件与接线

| 板子 | 接线和构建区别 |
| --- | --- |
| XIAO ESP32-S3 | D4/GPIO5 → SDA，D5/GPIO6 → SCL，GND 共地，INT/SYN 留空，轮询读取。编译借用 M5AtomS3 的 ESP32-S3 配置（8 MB、DIO、hardware-CDC），实际使用 XIAO 引脚，不调用 M5 初始化或 PSRAM。 |
| AtomS3R-M12 | 独立 M5AtomS3R 板型，8 MB Flash、OPI PSRAM。`atom_camera` 通过 USB 按请求返回 VGA JPEG，不是 UVC，不启用 Wi-Fi，也不用在 Atom 上接 ToF。手机用 `atom_wifi`。 |

早期蓝板实测是 ToF VCC 接 XIAO 3V3，板内还有稳压器，供电余量未测。**外部 SDA/SCL 上拉跟随 VCC，保持信号直连时不要把 VCC 改成 5V。** 调试时由 USB 给主控供电；便携方案计划用两路 USB 分别给两块板供电。

刷写前先确认实物和端口，保留原始 Flash。两块 ESP32 的 USB VID 相同，不能靠 VID 认板。历史固件或本地编译目录也不能证明板上当前跑的是哪一版。

## 接线后的最小验收

1. 完全断电后重新接入，核对端口、设备身份和 I²C 地址 `0x29`。
2. 查 CNH（各区域的距离直方图）配置、帧序号、原始数组和缩放值。旧 4×4 为 16 区 × 24 档；H3 为 64 区 × 16 档，别用旧尺寸验新固件。
3. 分别采一段墙面和一段墙前有物体的画面，记下摆放条件，比较峰形和距离响应。握手失败先查供电、接线和上电状态，保留失败记录。

## 采集与离线检查

以下是电脑 USB 工具。每次输出都用 `artifacts.local/hardware-bringup/captures/` 下**尚不存在的目录**，采集和回放用不同目录。先枚举端口；枚举不会打开串口。只有已核对的 ToF 板单独连接时才用 `auto`，多个 Espressif 设备会停止自动选择。

```powershell
$py = 'artifacts.local/hardware-bringup/venv/Scripts/python.exe'
$tools = 'research/active/hardware-bringup/host'
& $py -B "$tools/capture.py" list-ports
& $py -B "$tools/capture.py" capture --port auto --seconds 20 --output '<新采集目录>' --label 'wall'
& $py -B "$tools/capture.py" replay --input '<raw.bin 或旧 serial.txt>' --output '<新回放目录>'
& $py -B -m unittest discover -s $tools -p 'test_*.py'
```

- [回放](host/capture.py)不访问串口。正常结束应显示 `FRAMES_RECORDED`；没有有效帧或发生异常时，退出码非零，保留原始记录查原因。`--firmware '<固件.bin>'` 只对指定文件算哈希，不从设备读回。
- [实时矩阵](host/monitor.py)直接使用上面 `capture` 后的参数，不写 `capture` 子命令。[直方图绘图](host/plot.py)用 `--input '<frames.jsonl>' --output '<新文件.png>' --label '<场景>'`。
- 原始整数、缩放因子、状态、目标数、无效值和设备时间都要保留。没有回波不表示前方无障碍，一张曲线也不能证明分出了多个目标。格式和换算见 [USB 采集协议](PROTOCOL.md)。

### 只录 Atom 或同时录两块板

先执行上面的 `$py` 和 `$tools` 赋值。只录相机时明确指定 Atom 端口；两路一起录时，采集和检查目录都放在 `artifacts.local/hardware-bringup/paired/` 下，不能重用目录。

```powershell
& $py -B "$tools/atom_capture.py" --port '<Atom串口>' --usb-otg --seconds 20 --output '<相机新目录>'

& $py -B "$tools/pair_capture.py" --camera-port '<Atom串口>' --tof-port '<XIAO串口>' --seconds 40 --output '<双路新目录>' --label '<实际场景>'
& $py -B "$tools/pair_inspect.py" --input '<上一步的双路目录>' --output '<新检查目录>' --plot
```

单录相机保存 JPEG、原始字节、序号、时间和解码结果。双路工具按电脑收到数据的时间找最近的画面，`UNKNOWN` 仍留空。只有确认 XIAO 运行 `xiao-cnh-diag-v2` 时，才给单路采集加 `--query-config`，或给双路加 `--tof-query-config`，读取启动配置。

## 目录与边界

[firmware/](firmware/) 放板端固件，[host/](host/) 放采集、回放和检查工具。两块板的验证结果分开记录。下面的文档保留的是**当时**的接线、固件、操作和判断；旧记录中的“下一步”不替代[当前结论](CURRENT.md)。

| 要找的旧记录 | 入口 |
| --- | --- |
| 现场怎么录 | [原地四步，150 秒](SIMPLE_CAPTURE.md) · [H3 采集清单](CNH_H3_COLLECTION_CHECKLIST.md) · [工具与旧数据兼容性](CNH_H3_CAPTURE_VALIDATION_20260928.md) |
| 设备、环境和早期读数 | [环境与离线检查](VALIDATION.md) · [Atom](LOCAL_ATOM_20260921.md) · [CNH 初测](LOCAL_CNH_20260921.md) · [诊断固件 v2](LOCAL_DIAGNOSTIC_20260921.md) · [早期进展](REVIEW_NEXT_20260921.md) |
| 两路传输和校验值 | [并行采集](LOCAL_PAIR_20260921.md) · [原始字节与串口释放](TRANSPORT_20260921.md) · [单路索引](evidence-index.json) · [双路索引](pair-evidence-index.json) |
| 设备方向和响应 | [靠近与退远](LOCAL_HANDHELD_20260921.md) · [方向检查](ORIENTATION_CHECK.md) · [上下轴分段](MANUAL_VERTICAL_CHECK.md) · [手机经电脑中转](PHONE_VIEW.md) |
| 直方图比单个距离多了什么 | [固定波形](CNH_FINGERPRINT_20260921.md) · [前景和背景](CNH_COMPONENTS_20260921.md) · [弱后峰](CNH_LATE_ECHO_20260921.md) · [逐帧回放](CNH_REPLAY.md) · [收益与代价](CNH_INCREMENTAL_20260921.md) |

整理前全文见 Git `064d3435`。
