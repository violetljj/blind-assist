# 第一次运行 BlindAssist

[English](QUICKSTART_EN.md) · [换电脑](NEW_COMPUTER_HANDOFF.md) · [已经有 APK，直接装到手机](DEVICE_REGRESSION.md)

**只改文档**，有 Git 和 PowerShell 7 就够了。**想在手机上看首页**，先在电脑上生成调试包。
这两件事都不需要眼镜、研究数据集或发布密钥。首次运行可能要下载 Gradle 和依赖。

## 先取源码

```powershell
git clone https://github.com/violetljj/blind-assist.git
Set-Location blind-assist
git status --short --branch
```

新克隆的仓库应显示 `master`，下面没有改动文件。已有仓库直接进入根目录，保留手头的改动。

## 只改文档

改完后在仓库根目录运行：

```powershell
git diff --check
pwsh -NoProfile -File scripts/check_docs_index.ps1
```

第一条正常时没有输出，第二条应显示 `Documentation index check passed`。
脚本只查常用页面里的本地路径，新增的页内跳转和外链还要自己点开看看。
改了开源维护规则或公开模型清单，再运行 `pwsh -NoProfile -File scripts/check_open_source_readiness.ps1`。
不必为改文档安装 Android SDK。

## 在 Windows 上生成调试包

准备 JDK 17 和 Android SDK Platform 37。先检查环境：

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 -PreflightOnly
```

看到 `ENVIRONMENT_READY` 后，再打包：

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDebug
```

看到 `GRADLE_COMMAND_COMPLETE: exit_code=0` 后，按下表找 APK：

| 你的仓库 | 调试包 |
| --- | --- |
| 普通克隆 | `app/build/outputs/apk/debug/app-debug.apk` |
| `artifacts.local/` 是指向外部目录的链接 | `artifacts.local/work/gradle-build/app/outputs/apk/debug/app-debug.apk` |

- **报 `ENV_BLOCKED`**：环境检查没过。按提示检查 JDK、SDK 路径或 Gradle 下载，见[新电脑配置](NEW_COMPUTER_HANDOFF.md)。
- **报 `GRADLE_COMMAND_FAILED`**：环境已通过，往上找 Gradle 报错的任务和原因。
- **想在手机上试**：按[安装与真机检查](DEVICE_REGRESSION.md)操作。现场做融合演示要另打 `demo` 包，按[硬件演示指南](HARDWARE_OBSTACLE_DEMO.md)准备模型和设备。

如果改了主应用代码，可用下面的命令分别跑单元测试和静态检查。其他模块看[代码地图](CODE_MAP.md)。

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:testDebugUnitTest
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:lintDebug
```

2026-10-15 在 Windows 上做过上述环境检查。[Linux 命令](QUICKSTART_EN.md#linux)来自持续集成配置；
全新 Linux 电脑和 macOS 仍待验证，分别见 [#26](https://github.com/violetljj/blind-assist/issues/26) 和 [#7](https://github.com/violetljj/blind-assist/issues/7)。

## 第一次贡献

先读[贡献指南](../CONTRIBUTING.md)，从[新手任务](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)里选一项，留言认领，按说明修改和验证。外部贡献者在 PR 里写清跑了什么、结果怎样、哪些没测、是否改变默认应用。
模型、权限、提醒策略、签名、研究评测规则或默认行为的大改动请先讨论。

一般问题发到 [Discussions](https://github.com/violetljj/blind-assist/discussions)，安全或隐私问题按[安全说明](../SECURITY.md)私下报告。相机原片、设备日志、个人信息、凭据、受限数据、SDK 文件、APK 和 `artifacts.local/` 不要提交。

BlindAssist 是研究原型。`UNKNOWN` 表示无法判断，不代表前方畅通。能打包、跑通模拟或拿到评测分数，都不能证明导航安全。见[研究与评测规则](formal/RESEARCH_GOVERNANCE.md)。
