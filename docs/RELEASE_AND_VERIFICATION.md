# 交付 BlindAssist 前要检查什么

日常开发按改动选检查。要把 APK 交给别人，再核对**实际交付的那个文件**，并写清哪些功能在什么设备上试过。
能打包、能安装、提醒是否可靠，是三个不同的问题。

## 验证分级

| 改了什么 | 先做什么 | 什么时候还要多测 |
| --- | --- | --- |
| 文档、注释、协作规则 | 检查文本、路径和链接，见[快速开始](QUICKSTART_ZH.md) | 改了命令或用法，再核对相应脚本和实际操作 |
| 单个模块的 Kotlin 逻辑 | 跑相关单测或静态检查 | 影响模块接口、状态传递或 Android 资源时，补做构建 |
| 相机、检测、风险判断、提醒、权限、模型 | 跑相关测试和检查，再做 `:app:assembleDebug` | 要交付，或改变了风险规则、设备行为时，做[真机回归](DEVICE_REGRESSION.md) |
| 演示包、交付候选、里程碑 | 跑完整的相关测试和 lint，构建调试包，校验交付 APK | 有设备时在目标机上走一遍交付流程；融合演示还要按[演示指南](HARDWARE_OBSTACLE_DEMO.md)检查 |

没测的项目写 `NOT_TESTED`；失败的项目保留错误、影响和下一步。没有真机就不能说已经验证了设备表现。

## 选对安装包

| 用途 | Windows 构建命令 | 说明 |
| --- | --- | --- |
| 开发调试 | `pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDebug` | 可调试，生成 `debug/app-debug.apk` |
| 现场演示 | `pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDemo` | 不可调试，生成 `demo/app-demo.apk`；与同一环境的调试包共用包名和调试签名，不会并排安装 |

两条相对路径都从 `app/build/outputs/apk/` 算起。若 `artifacts.local/` 链接到外部目录，则从
`artifacts.local/work/gradle-build/app/outputs/apk/` 算起。见[本地产物说明](LOCAL_ARTIFACTS.md)。

这两种包都不是生产签名包。真正的 `assembleRelease` 或 `bundleRelease` 需要在本机配置 `keystore.properties`；
密钥和密码不要提交。签名与版本配置见 [app/build.gradle.kts](../app/build.gradle.kts)。

**只给 arm64-v8a 手机演示融合？** 在装好本地 QAIRT SDK 的机器上可构建更小的单架构包：

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDemo -PenableDav2Snpe=true -PdemoArm64Only=true
```

只影响主应用的 Demo 包，仍输出到 `demo/app-demo.apk`。这不会改用旧式 JNI 解压，模型仍需[单独安装](HARDWARE_OBSTACLE_DEMO.md#安装融合模型)。
不确定设备架构、要给模拟器用或要恢复通用包时，去掉 `-PdemoArm64Only=true` 重新构建。

主应用默认只带 QNN HTP 的 v75 配套库，不裁 Android ABI。[目标检测器](../core/vision/src/main/java/com/linnan/blindassist/vision/ProductionDetectorRoutePolicy.kt)
只在 SM8650、arm64 且 FP16 能力检查通过时尝试 QNN，其他设备仍走 CPU。EgoGeom 调试页也只加载 v75。
跨芯片做旧版基准测试时，如果测试要从主 APK 提取其他版本的库，构建目标包时加 `-PfullQnnRuntime=true`，
例如 `pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDebug -PfullQnnRuntime=true`。
旧的 `-PqnnLegacyPackaging=true` 也默认保留全套库。打入更多库不会扩大主应用自动选择 QNN 的范围。

## 校验交付文件

先看 `git status --short`，确认构建时有哪些改动。以下以普通克隆的调试包为例，演示包或外置目录请替换 `$apk`。
在仓库根目录用 PowerShell 7 运行：

```powershell
$apk = 'app/build/outputs/apk/debug/app-debug.apk'
pwsh -NoProfile -File scripts/verify_release_apk.ps1 -ApkPath $apk
```

[校验脚本](../scripts/verify_release_apk.ps1)检查包名、签名和 16 KB 静态对齐，输出 JSON。
对照本次构建的 `packageName`、`versionCode` 和 `versionName`，记下 `sha256`。只传路径会读出版本，
不会断言版本符合预期；需要自动比对时，再传 `-ExpectedVersionCode` 和 `-ExpectedVersionName`。

找不到 `aapt`、`apksigner` 或 `zipalign` 时，检查 SDK Build-Tools，必要时传 `-AndroidSdkRoot`。
其余参数见 `Get-Help ./scripts/verify_release_apk.ps1 -Full`。静态对齐通过不等于已在 16 KB 设备上运行。

## 版本与文档

- 准备交付，或用户看得到的行为、兼容性、安全限制、模型、权限、核心架构有实质变化时，说明是否需要改版本号及原因。不按任务次数升版本，也不改历史版本名。
- [README](../README.md) 写现在能做什么、怎么用；[更新记录](../CHANGELOG.md) 写实际发布的改动；[开发日志](../DEVELOPMENT_LOG.md) 留下实现、验证和未解决的问题。
- 按 [APK 归档策略](APK_ARCHIVE.md)，只为演示、老师查看、交付候选、里程碑或明确要求留存安装包。归档时用 `pwsh -NoProfile -File scripts/archive_apk.ps1 -ApkPath $apk`，必要时用 `-ArchiveDir` 指定外部目录。对比归档和原 APK 的 SHA-256。
- [归档脚本](../scripts/archive_apk.ps1)目前把文件名中的包型写死为 `debug`，归档演示包时另记真实包型和来源。不论是否加 `-Milestone`，都会复制 APK 到外部归档。该开关会额外向 `releases/apk/` 写 JSON，不把 APK 放进 Git；脚本中的 `size_bytes` 可能为空，提交记录前用 `(Get-Item -LiteralPath $apk).Length` 核对并补齐。
- 推送前复查已暂存的改动、分支、上游和远端。仅向已获授权的 `origin` 正常推送，不强推。

## GitHub Release 自动化

**推送 `v*` 标签会触发公开发布流程。** 只有在获准发布、做完本版适用的检查并更新 `CHANGELOG.md` 后才推送。
[发布工作流](../.github/workflows/release.yml)做的是以下几件事：

1. 确认标签等于 `v` 加源码中的 `versionName`，从标签对应的代码重新构建**调试签名的评估包**，不上传本地演示包。
2. 校验包名、版本号、签名和 16 KB 静态对齐。检查失败就停止。
3. 生成 `SHA256SUMS`、`release-manifest.json`、`apk-verification.json`，用 `RELEASE_VERIFICATION.md` 作为发布说明。
4. 如果同名 Release 已存在就停止，不覆盖原文件。

发布成功只说明上述流程完成，不代表生产部署、用户效果或导航安全已经验证。
[新电脑配置](NEW_COMPUTER_HANDOFF.md) · [手机安装与验收](DEVICE_REGRESSION.md)
