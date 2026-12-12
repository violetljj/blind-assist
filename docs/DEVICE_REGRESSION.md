# 把 APK 装到手机上，检查改动是否生效

**只想试用或验收当前首页，不要运行 `run_device_regression.ps1`。** 它会清空应用数据和设备日志，
还会找旧版的“使用手机摄像头”按钮。现在首页的“开始辅助”打开的是硬件辅助页。
[旧脚本的适用范围](#旧版手机相机回归脚本)见文末。

## 安装并核对版本

手机至少需要 Android 8.0（API 26）。电脑装好 Android SDK Platform-Tools。打开手机的 USB 调试，用数据线连接电脑，在 PowerShell 7 中运行：

```powershell
adb devices -l
```

如果找不到 `adb`，把 SDK 的 `platform-tools` 目录加入当前终端的 `PATH`，或用其中 `adb.exe` 的完整路径。
下面假设只连着一台目标手机，状态为 `device`。显示 `unauthorized` 时解锁并确认 USB 调试授权；
多台设备在线时，把下面命令开头的 `adb` 换成 `adb -s <序列号>`。

先按[快速开始](QUICKSTART_ZH.md#在-windows-上生成调试包)找到这次生成的 APK。下面以普通克隆为例；
如果仓库使用外置目录，改用 `artifacts.local/work/gradle-build/app/outputs/apk/debug/app-debug.apk`。

```powershell
$apk = 'app/build/outputs/apk/debug/app-debug.apk'
adb install -r $apk
```

看到 `Success` 后再查手机上的版本，和[待测 APK 的版本](RELEASE_AND_VERIFICATION.md)对照。只查版本不能区分版本号相同的两次构建，记录时也要写下 APK 的 SHA-256。

```powershell
adb shell dumpsys package com.linnan.blindassist | Select-String -Pattern 'versionCode|versionName'
Get-FileHash -Algorithm SHA256 -LiteralPath $apk
```

**如果看到 `INSTALL_FAILED_UPDATE_INCOMPATIBLE`**，常见原因是同包名的旧应用签名不同。
先查旧版本，优先换用相同签名的包或另一台测试机。卸载会丢失应用内数据，包括未导出的录制。
只有确认数据已妥善保存、用户明确同意卸载后，才用 `adb uninstall com.linnan.blindassist`，再重新安装。

## 从首页开始，再回到首页

| 操作 | 应该看到什么 |
| --- | --- |
| 点桌面图标，首次打开时完成或跳过引导 | 进入首页，能找到“开始辅助”“融合演示”和“数据采集”；不会自动启动辅助 |
| 点“开始辅助” | 进入“前视辅助”。没连硬件时应显示“暂时无法判断”和“等待设备连接”，不能把没有报警理解成前方畅通 |
| 点“结束辅助” | 回到首页，不再停留在硬件辅助页 |

没有眼镜也能检查这些页面。要确认测距、掉线提示、语音和震动是否有效，按[硬件演示指南](HARDWARE_OBSTACLE_DEMO.md)接设备实测。
改了录制或导出，就按[手机采集说明](PHONE_DATA_CAPTURE.md)实际录一段、导出并检查文件。只打开页面不算测过这些功能。

## 自动检查首页

下面的 [Compose 测试](../app/src/androidTest/java/com/linnan/blindassist/ui/compose/BlindAssistComposeTest.kt)检查首页、启动辅助和返回首页。
在测试机上运行，先导出需要保留的录制。Gradle 会安装调试包和测试包，测试会授予相机权限。这条命令不是普通覆盖安装。
若有多台设备，给脚本加上 `-AndroidSerial <序列号>`，放在 Gradle 任务名前。

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:connectedDebugAndroidTest '-Pandroid.testInstrumentationRunnerArguments.class=com.linnan.blindassist.ui.compose.BlindAssistComposeTest#homeStaysIdleUntilStartAndEndsBackAtHome'
```

检查测试报告里这条用例确实执行并通过。它不检查传感器读数、报警时机、听感或 TalkBack 体验。若手头没有手机，写明 `NOT_TESTED`，不要拿编译成功代替。

## 无障碍回归矩阵

改了界面、反馈、导航或输入方式，先跑相关自动化，再用 TalkBack 实际走一遍受影响的流程。
焦点、布局或输入方式有变化时，再按下表补测。下表列的是检查方法，不是通过记录。

| 测什么 | 怎么判断 | 记录什么 |
| --- | --- | --- |
| Compose / connected 自动化 | 控件名称、角色、状态、点击或焦点断言通过；适用时启用 Android 无障碍检查 | 运行的用例、设备/API、结果与失败节点 |
| TalkBack | 从冷启动到开始、理解连接状态、结束和再次进入。朗读顺序合理，能听懂状态变化，不必看颜色或猜按钮位置 | 系统和读屏版本、语言、实际听到的内容与步骤 |
| Switch Access、键盘或方向键 | 不触摸屏幕也能完成同一流程，焦点可见、顺序稳定、能退出 | 每种输入方式、焦点路径和卡住的位置 |
| 大字体和放大显示 | 关键文字不截断，按钮不重叠、不消失，滚动后仍能操作 | 窗口尺寸、缩放档位和截图 |
| 触控与视觉辨识 | 触控目标通常至少 `48dp`；普通文字对比度至少 `4.5:1`，大字至少 `3:1`；颜色不是唯一状态提示 | 测量结果或审查记录 |

记录 APK 或提交、设备和 Android 版本、所用辅助技术及版本、语言、窗口和缩放、操作步骤、结果和本地证据目录。
逐项写 `PASS`、`FAIL` 或 `NOT_TESTED`，说明没验证什么。例如，普通触摸通过、TalkBack 失败，就分别记录。
自动化、手工可达性和目标用户研究是三种不同的结果；都不能据此声称导航安全。
[既有无障碍检查记录](accessibility/DEFAULT_FLOW_AUDIT.md)只覆盖当时列出的范围。

## 旧版手机相机回归脚本

[脚本](../scripts/run_device_regression.ps1)仅适合仍有“使用手机摄像头”入口和 `BlindAssistPerf` 日志的旧版本。
它先安装 APK，执行 `pm clear com.linnan.blindassist`、授予相机权限并清空 logcat，**之后**才查找旧入口。
即使最后找不到按钮，数据也已经清了。只在明确获准清除数据和日志的专用测试机上使用。

确认只连着一台在线设备，并把 `$apk` 设为对应旧版 APK 的实际路径后，命令是
`pwsh -NoProfile -File scripts/run_device_regression.ps1 -ApkPath $apk`。
`-AdbPath` 可指定 `adb.exe`；`-SampleSeconds` 默认 90 秒；`-RunConnectedAndroidTest` 会先运行 `:app:connectedDebugAndroidTest`。

脚本冷启动 `.MainActivity`、处理引导，检查相机页、检测状态、模型加载、性能日志是否增加、应用是否留在前台以及是否有崩溃或无响应记录。
在 `artifacts.local/evidence/device-regression/<时间戳>/` 下先看 `summary.json` 的 `status` 和失败时的 `error`，
再查 `BlindAssistPerf`、`gfxinfo`、`meminfo`、界面 XML 和截图。原始日志和截图留在本地，不提交 Git。
需要交付时按 [APK 归档策略](APK_ARCHIVE.md)留存，日常调试不必归档。
