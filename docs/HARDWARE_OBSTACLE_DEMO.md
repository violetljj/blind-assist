# 在手机上演示眼镜避障

**第一次接上眼镜，先试“开始辅助”。** 它用测距板判断前方是否可能有障碍，不用另装融合模型。要区分头部和身体前方的障碍，再试“融合演示”。

| 首页入口 | 适合做什么 | 需要什么 |
| --- | --- | --- |
| [开始辅助](#开始辅助) | 看 8×8 距离网格，听基础提醒，回看刚才的判断 | H3 测距板和 Atom 相机；相机掉线后仍可测距 |
| [融合演示](#融合演示) | 看头部区、身体区和触发来源，比较两种深度模型 | H3、Atom 相机和姿态传感器、[兼容的手机和模型包](#安装融合模型) |
| [数据采集](PHONE_DATA_CAPTURE.md) | 保存原始图像、测距和姿态数据，导出 ZIP | H3、Atom；可选择不录姿态 |

三项功能不要同时开。H3 一次只允许一个 TCP 客户端，电脑上的实时预览也算。先关掉上一个连接，再换页面。

**这是研究演示，不能替代盲杖。** 建议固定设备，把一个大纸箱移入、移出画面，观察数据和提示，不用靠提醒试走。`UNKNOWN` 是暂时无法判断；没响、没亮或显示 `CLEAR`，都不代表可以通行。

## 开始辅助

1. 给两块板供电，用已配好的 2.4 GHz 手机热点或同一局域网连接。日常演示不用电脑。没配过网，先看[硬件接入](GLASSES_HARDWARE_ROUTE.md)。
2. 首页点 **开始辅助**，进入“前视辅助”。默认会自动寻找设备。若没连上，点 **重新发现并连接**。也可展开 **设备连接**，确认 **Wi-Fi 直连** 已开启，填 **相机 IP** 和 **ToF IP**，点 **连接指定设备**。
3. 看 **有效测距区域** 和 **最近触发测距**。展开 **感知数据** 可看原始 8×8 网格和帧号。橙色是触发提醒的区域，其他颜色不代表安全。相机画面只供对照，不能把网格和画面逐像素对应。
4. 用 **语音提示** 和 **震动提示** 分别控制反馈。点 **结束辅助** 回到首页。离开页面会停止连接和反馈，不支持锁屏持续运行。

### 为什么有画面却不提醒

| 页面状态 | 说明和处理 |
| --- | --- |
| 设备已连接，当前未触发提示 | 画面和测距都在更新，但当前没有触发。检查有效区域数和距离变化，别把“已连接”当成每一格都测准了 |
| 仅测距模式 | 相机不可用，旧画面会清掉，基础测距提醒仍可工作。检查 Atom 地址和供电 |
| 仅画面 · 测距不可用 | 此时不会发障碍提醒。检查 XIAO 供电、H3 固件和是否有其他客户端占用 |
| 等待设备连接 | 两路都不可用。检查手机热点是否开启、两块板是否在同一网络；切网后重新发现设备 |

当前 H3 只使用基础测距，**感知数据** 里的 **A+LOCAL 实验模式** 会禁用，这是预期行为。手机能知道上次收到有效数据是什么时候，不知道传感器是什么时候曝光的，所以这里不用两块板的数据做时间融合。

单路超过 750 ms 未更新就不能继续用旧结果。重复、倒退或损坏的 H3 帧不会刷新计时；约 3 秒没有有效帧时会断开重连。日志里的 `tofTimingBasis=host_receipt_only`、`tofAgeMs=null` 和 `tofReceiptAgeMs` 表示只算手机收包后的时间，不包含之前的网络积压。

### 什么时候会再提醒

- 首次触发立即提醒。持续触发时，首页的“安静 / 标准 / 更频繁”分别间隔 **20 / 12 / 6 秒**。这个选项不改变首次触发条件。
- 距上次提醒至少 1 秒、读数缩短至少 30 厘米时，会追加“前方测距变近”。这只是距离变化，不是追踪到了同一个物体。连续 1 秒未触发后，再出现障碍会作为新事件提醒。
- 原本正常的测距中断时提醒一次，恢复时再提示；刚打开、还没连上时不会反复报失联。
- 首页设置的语言、语音风格、震动强度和关怀模式在下次开始辅助时生效。辅助页的语音、震动开关会同步回首页。场景和旧版相机调试选项不改变这套测距规则。

### 保存和回放

点 **保存刚才 20 秒**，可保存最近最多 20 秒、256 帧的测距、判断和提示请求。刚连接时可能不足 20 秒。要记录画面，提前展开 **记录 / 回放**，打开 **附带画面抽帧**。每秒最多 2 张、每张最大 320×240，关闭会清掉尚未保存的图像。需要完整原图请改用[数据采集](PHONE_DATA_CAPTURE.md)。

从列表点 **回放**，可拖时间轴、播放或暂停。回放只展示当时的判断，不重新推理，也不发声或震动。离开页面后回放暂停；点 **返回实时** 才重新连接。记录里的语音入队或震动请求不能证明人实际听到或感受到。

记录只保存在 App 私有目录，不自动上传或淘汰。最多 50 条、合计 50 MB，单条不超过 8 MB。**导出** 会将 JSON 和可选的 Base64 图像写到指定位置；**删除** 需要确认，不影响已导出的副本。

### 检查安装朝向

画面和测距都实时可用时，展开 **安装朝向检查**。固定设备和背景，找一个比背景近至少 20 厘米的大平面目标。依次移开目标、放在画面中央、移到左侧、移到右侧，每次点 **采集当前步骤** 并保持 2 秒，至少要收到 5 个不同的新测距帧。

断流会中止当前步骤，换连接或切回放会清空检查。它只核对左右方向是否大致一致，不会标定像素、距离或自动调整参数。融合页的安装高度要另行标定。

## 融合演示

以下按 **10.20.1（64）含“深度模型”开关的源码**说明。较早的同版本安装包可能没有这个开关。10.19.1 的旧实验页只显示结果；现在可以开语音和震动。

1. **第一次用或换过网络**：先到 **数据采集 → 自动寻找设备**，确认 RGB、ToF、IMU 都已就绪。无需录制，点 **打开融合实验** 即可切换。融合页复用采集页保存的地址，不读“开始辅助”里的地址。之后也可从首页点 **融合演示**。
2. **开始前**：先看 **深度模型** 和 **演示规则** 的选择。首次默认用 DAV2-S，演示规则开启。模型可在待机时预加载，点 **开始演示** 后才连接三路传感器。看到“积累 ToF 历史”时等够 8 帧。
3. **标定高度**：保持眼镜的安装位置不变，低头看空地，点 **低头看空地，标定安装高度**。等提示显示“本次低头标定”和数值后再抬头平视。如果显示“未找到稳定地面”，用的仍是原值，可以重试。每次开始默认高度是 1.35 米。
4. **看提醒**：头部区和身体区分别判断。最近 3 帧中同一区至少 2 帧触发，才确认报警。区内的 ToF、RGB 标签表示当前帧的触发来源，标签亮一次不一定会响。取景框是 1 米和 2 米处检测区域的投影，不是物体轮廓。
5. **结束或切换**：点 **停止**，等“释放中…”消失。要比较模型或规则，在停止后切换，再点 **开始演示**。选择会保留。返回或离开页面也会停止推理和连接。

### 提示怎么读

| 提示或现象 | 含义与下一步 |
| --- | --- |
| “本机尚未安装实验模型包” | APK 不自带这套文件，先按[部署步骤](#安装融合模型)安装 |
| “UniDepth 模型未部署” | 缺少可选模型或配套射线文件。可先用默认 DAV2-S，或补装 `-WithUniDepth` |
| “实验不可用” | 看后面的报错。检查安装包是否包含 SNPE 运行库、芯片是否兼容、模型与标定文件是否齐全 |
| “等待匹配的 IMU 姿态” | 先确认采集页能收到姿态。手机必须在收到 ToF 前的 100 ms 内收到可用姿态，才会继续判断 |
| “姿态超出实验范围” | 设备上仰超过 10° 或左右倾斜超过 25°。摆正设备，平视或略低头 |
| “仅 ToF 强档” | 当前没有 100 ms 内的配对图像，或图像深度没法换算成米。只用了 ToF 模型，并非完整融合，也不同于首页的基础测距 |
| 有画面但结果过期 | 预览与推理各自更新。超过 750 ms 的结果不能触发提醒；展开 **开发者详情** 看处理耗时和跳帧数。演示优先用预编译的 `demo` 包 |
| 屏幕显示提示，但没听到 | 查本页的语音开关、中文语音引擎和媒体音量。画面可保留约 1.5 秒，报警显示还会短暂保持，不能据此判断刚刚发过声 |

持续报警通常每 6 秒重复一次；报警区域变化时，距上次提醒至少 1.5 秒可提前提示。语音和震动分别控制，不使用首页的重复间隔。

### 两个开关分别改什么

- **深度模型**决定怎么把图像里的远近换算成米。默认 DAV2-S 用 ToF 校正深度。打开后换成 UniDepth-V2-S（方向 A）：先用本帧 ToF，至少要有 5 个有效区；不够就试着用地面和安装高度估算，再不行就沿用上次的比例。都不可用时，RGB 不提供距离判断。
- **演示规则**决定何时提醒。开启时把相机和 ToF 之间的俯仰角按 0° 处理。根据最近 2 秒加速度大小的波动判断走停（标准差至少 0.015 g，样本不足按站立）。走动时提醒距离为 1.8 米，站立时为 0.8 米。若 ToF 模型已报警但对应区域没测出距离，仍保留报警。关闭后使用原冻结 v2 规则，不会自动把深度模型切回 DAV2-S。

实时演示只用当时已经收到的数据。离线评测可能使用整段平均姿态、时间更近但稍后才到的画面。即便选了相同规则，页面表现也不能代替[正式离线评测](../research/active/hardware-bringup/FROZEN_FUSION_EVAL_RUNBOOK.md)。

### 同一趟，基础测距和融合各会提醒几次？

用带 **记录提醒对照** 开关的实测包。默认关闭。打开后，同一批测距数据交给两套判断，只有融合按本页的开关发声或震动。基础测距只记录如果用标准档会发出哪些提醒，不会再开一条连接。**选场景只给记录起名字，不会告诉算法答案。** 玻璃门场景测试的是眼前的东西会不会触发提醒，没有加载专门识别玻璃的 G2 或 G3.1。

1. **布置一趟只测一件事。** 用软质横杆或正面的关闭玻璃门，预先在障碍前留出余量，划一条停止参考线；另做一趟沿橱窗平行经过和一趟走空走廊。用支架移动设备或由能看清现场的人操作，同伴负责标记。不要让人靠提示去试撞。支架移动可能被判为站立，别和佩戴行走混算。
2. 在 **融合演示** 打开 **记录提醒对照**，选 **悬空横杆 / 正对玻璃门 / 路过橱窗 / 空走廊** 之一。按上面步骤启动并标定。保持起点、速度和安装角度可比。检查语音、音量和三路输入；准备好后点 **标记起点**。预热期间的请求另存，不重置提醒间隔，之前一直在报也要记下来。
3. 正面两种场景到线即停，由同伴点 **到达参考线**。再等片刻，保留可能的迟报。经过橱窗或空走廊不用标线。每趟点 **停止**，看保存状态，再开下一段。退到后台、出错、到达 3,000 次检查上限（约 5 分钟）也会尝试保存，和正常结束分开看。一次检查约 100 毫秒，同一帧可能被检查多次。
4. 看三件事：**到线前有没有报，横杆有没有提醒头部，没东西挡路时被打扰了几次。** 页面分开显示提醒请求与语音引擎开始回调。回调不是实际出声。没有标起点、缺数据、语音关闭、没收到回调都不能当作“没有误报”。

记录保存在手机应用专属的 `files/alert-trials/`，不含图像或录音。卸载前先导出。下例只读取这次指定手机的对照记录，文件名与停止后的提示一致。每次用新目录，保留中断段。

```powershell
$serial = '替换为目标手机序列号'
$out = "artifacts.local/work/alert-trials-$(Get-Date -Format yyyyMMdd-HHmmss)"
New-Item -ItemType Directory -Path $out -ErrorAction Stop | Out-Null
adb -s $serial pull /sdcard/Android/data/com.linnan.blindassist/files/alert-trials $out
if ($LASTEXITCODE -ne 0) { throw '拉取失败，保留手机原件' }
Get-ChildItem -LiteralPath $out -Filter 'trial-*.json' -Recurse | ForEach-Object {
    $_.Name
    python -X utf8 -B research/active/hardware-bringup/host/score_alert_trial.py $_.FullName
    if ($LASTEXITCODE -ne 0) { throw '本段无法核对，请检查记录' }
}
```

**要量实际出声时间**，另用一台设备在获准的受控场地同时拍到计时、标线和手机声音。只拍设备和场地，不拍无关人员。对照屏幕计时把声音起点换成毫秒。另存复核文件，原始记录不改。下面是格式示例，不是实测值：

```json
{"trial_id":"从本段 JSON 复制","source":"现场录像文件名","reviewed_full_interval":true,"uncertainty_ms":200,"onsets":[{"id":"fusion-2","ms":7240}]}
```

- 逐次核对起点到结束之间的障碍语音。能对应请求时填该行 `id`，不确定就只写 `ms`；核对完整段确实没有出声时填空数组。录音不全就不用这个文件。
- 按计时刷新、录像同步、人工点线等误差填写 `uncertainty_ms`。对[核对脚本](../research/active/hardware-bringup/host/score_alert_trial.py)传入本段 JSON 后追加 `--audio 复核文件路径`。正数表示在线前，负数表示在线后，误差范围内不分先后。收包到出声不含传感器曝光与传输。基础测距静默，不能推算它的实声时间。
- “仅交换测距行列”只排查安装方向；“估算报警状态时长”按状态保持到下次检查或测距过期计算，不是声音持续时间。[已有录像里，提醒次数变少，报警反而持续更久](../research/active/hardware-bringup/THREE_SCENES_20261213.md)。

## 安装融合模型

基础辅助和原始数据采集不用装融合模型。要演示融合，顺序是 **先装 debug → 写入模型 → 覆盖安装 demo → 系统预编译**。脚本靠 `adb shell run-as` 写入 App 私有目录，直接装不可调试的 `demo` 包后再写会失败。

在仓库根目录使用 PowerShell 7。先按[快速开始](QUICKSTART_ZH.md)准备 Android 环境，让终端能运行 `adb`。已有验证使用 S24 Ultra（骁龙 8 Gen 3、HTP v75）、QAIRT 2.47.0.260601、NDK 27.0.12077973 和 CMake 3.22.1。通过 `QAIRT_ROOT` 指向本机 SDK。其他芯片不能仅凭构建成功推断可用。

[安装脚本](../scripts/install_mobile_fusion_assets.ps1)只复制现成文件，不下载模型，也不安装 APK。需要的文件在 `artifacts.local/work/` 下：

| 子目录 | 文件 |
| --- | --- |
| `dav2s-mobile-20261012/` | `dav2s_686x518_fp32.dlc` |
| `mobile-fusion-integration-20261012/` | `camera.json`、`atom_remap.bin`、`cnh_strong_m3.onnx`、`cnh_strong_calibration.bin` |
| `unidepth-atom-app-20261118/`（可选） | `unidepth_s_atom_658x490_fp32.dlc`、`unidepth_s_atom_rays_658x490.raw` |

**已有 12 月 13 日的实测包，不用重新构建。** 在仓库根目录运行下面几行，确认能找到两个包，再往下看安装步骤。如果手机已经装好这副眼镜的融合模型，只需覆盖安装 demo 并预编译，跳过 debug 和写模型两步。

```powershell
$apk = 'artifacts.local/work/alert-trial-20261213'
$debugApk = (Resolve-Path "$apk/debug/BlindAssist-10.20.1-debug.apk" -ErrorAction Stop).Path
$demoApk = (Resolve-Path "$apk/demo/BlindAssist-10.20.1-demo.apk" -ErrorAction Stop).Path
```

**从源码构建**才运行下面这段。显式开启运行库，避免缺少 SDK 时只构建出不能跑融合的 APK。

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDebug :app:assembleDemo -PenableDav2Snpe=true
if ($LASTEXITCODE -ne 0) { throw '构建失败，不安装旧包' }
$apk = 'app/build/outputs/apk'
if ((Get-Item -LiteralPath 'artifacts.local').LinkType) {
    $apk = 'artifacts.local/work/gradle-build/app/outputs/apk'
}
$debugApk = "$apk/debug/app-debug.apk"
$demoApk = "$apk/demo/app-demo.apk"
```

**安装到指定手机。** 用 `adb devices -l` 查到目标手机，替换下方序列号。两种包须使用同一个调试签名，才能用 `-r` 保留原数据。若签名冲突，先核对密钥和已装版本，不要卸载或清数据。更新模型会替换同名文件，若需保留旧模型和部署记录，请先备份。

```powershell
$serial = '替换为目标手机序列号'

adb -s $serial install -r $debugApk &&
    pwsh -NoProfile -File scripts/install_mobile_fusion_assets.ps1 -Serial $serial &&
    adb -s $serial install -r $demoApk &&
    adb -s $serial shell cmd package compile -m speed -f com.linnan.blindassist
```

要装 UniDepth，把 `-WithUniDepth` 加在安装脚本那行的 `-Serial $serial` 后、`&&` 前。这个模型限研究演示（CC BY-NC），使用了这款 Atom 镜头的标定参数，换镜头需重新导出。

脚本逐个核对 SHA256，文件写入 App 私有的 `no_backup/fusion-experiment/`，核对结果写到 `mobile-fusion-integration-20261012/device-assets-receipt.json`。检查最后一条预编译命令是否成功，再回到[融合演示](#融合演示)。要用 `run-as` 取数据时，可用同一签名覆盖装回 `debug` 包。

## 验证到了哪一步

- **基础辅助**：[H3 接入与回归](../CHANGELOG.md)验证了连接和基础测距处理。每次只对新样本计算，界面重绘不会生成新的测距。算法检查每格可能覆盖的范围是否与正前方区域相交，不规划绕行路线。有效格要求有目标、`status=5`、`quality=KNOWN`、距离大于 3 mm。[实现和几何假设](../core/assist/src/main/java/com/linnan/blindassist/risk/TofCorridorDemo.kt) · [仿真对照，非实机准确率](../research/active/dtr-r0/nearfield/TOF_FOV45_20260920.md)
- **模型速度**：S24 Ultra 上，预编译后 ToF 模型从约 300–400 ms/帧降至约 42 ms/帧。这不是从采样到听见提示的总延迟。[版本记录](../CHANGELOG.md#10201--2026-10-14演示包) · [首次接入](../research/active/hardware-bringup/MOBILE_FUSION_INTEGRATION_20261012.md) · [输入和数值检查](../research/active/hardware-bringup/FUSION_INPUT_AND_MEASURED_GEOMETRY_DEV_20261013.md)
- **切换模型**：手机回放了 5 段旧录制，只有 2 段能对照身体区距离与 ToF 读数。两者差值的中位数分别从 0.12 降到 0.02 米（22 帧）、从 0.22 降到 0.03 米（39 帧）。在另一段只能用地面估算的回放中，新方法多报了 10 帧。尚需佩戴眼镜验证三路实时输入和提醒体验。[回放与耗时](../research/active/hardware-bringup/DIRECTION_A_APP_INTEGRATION_20261118.md)

## 开发调试

### 辅助页性能诊断

安装匹配的 `debug` 与 `androidTest` APK，两块板在线、H3 未被其他程序占用时执行。以下命令假设只连接了一部调试手机：

```powershell
adb shell am instrument -w -r -e class com.linnan.blindassist.HardwareAssistPerformanceTest -e hardwareAssistPerformance true -e hardwareAssistPerformanceSeconds 15 com.linnan.blindassist.test/androidx.test.runner.AndroidJUnitRunner
```

诊断临时关闭再恢复语音和震动。结果在 App 缓存的 `hardware-assist-performance.json`、`hardware-assist-performance-gfx.txt`。快照变化率不是传感器帧率，进程 CPU 时间也包括测试采样，不能据此估算续航。要配合 Perfetto 查界面重绘，在测试包名之前加 `-e hardwareAssistComposeTrace true`；跟踪有额外开销，别和普通测量混用。

### EgoGeom 调试页

这页只在 `debug` 构建中提供，使用**手机后置相机和手机姿态传感器**，不属于上面的眼镜融合演示。需要匹配的 QNN 运行库和另行部署的模型（App 文件目录下的 `egogeom-v41-g2/`）。[模型与研究进展](../research/active/egogeom-omni-v0/CURRENT.md)

```powershell
adb shell am start -n com.linnan.blindassist/.debug.EgoGeomWearableDemoActivity
```

## 旧固件与电脑中转

**只在复现旧实验时看这里。** 旧 Wi-Fi 固件通过 UDP 3335 发送 10 Hz 测距，和当前 H3 的 TCP 数据不同。旧版 A+LOCAL 结果不能当成 H3 的验证。

**A+LOCAL**：A 只看测距，LOCAL 结合画面和测距检查正前方两个位置（索引 1、4）。任一方法触发就会提醒。只有 LOCAL 触发时，没有距离读数。没有画面，或估算的画面与测距延迟上限相差超过 250 ms 时，只用 A；测距过期则停止判断。关闭开关或模型加载失败时退回基础测距。阈值 A `0.4071309640537889`、LOCAL `0.7959699076137833`。[模型和校验值](../app/src/main/assets/hardware_local/local-v1.json) · [导出工具](../tools/export_hardware_local.py)

**旧 USB 中转**：需要对应 USB 固件和电脑观测台，不能与 Wi-Fi 固件同时采集。相机和 `xiao-tof-8x8-v1` 测距板接电脑，手机通过 ADB 连同一台电脑。若 `127.0.0.1:8766` 未运行，先在单独终端启动观测台：

```powershell
pwsh -NoProfile -File research/active/hardware-bringup/dashboard.ps1
```

确认手机和串口后，在另一终端开始限时采集：

```powershell
pwsh -NoProfile -File research/active/hardware-bringup/app-demo.ps1 -Action Start
```

在 **前视辅助 → 设备连接** 关闭 **Wi-Fi 直连**，查看画面和网格。USB 按电脑接收时间配对，超过 1.5 秒未更新即失效，不支持 LOCAL。结束后恢复 Wi-Fi 直连，并停止本次中转：

```powershell
pwsh -NoProfile -File research/active/hardware-bringup/app-demo.ps1 -Action Stop
```

停止脚本只处理本次创建的采集和 USB 映射，不关闭已有观测台。[旧版完整操作、测试、失败与 APK 校验值（Git 064d3435）](https://github.com/violetljj/blind-assist/blob/064d3435ed0a842b84767bc9bb486e7b61e29f46/docs/HARDWARE_OBSTACLE_DEMO.md)
