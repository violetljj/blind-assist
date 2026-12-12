# BlindAssist

[English](README.md) | **简体中文**

**一根横杆悬在半空，盲杖从下面扫过，手机能提前提醒吗？** BlindAssist 用眼镜上的相机和测距传感器观察前方，在 Android 手机上判断障碍会不会挡到头部或身体，再用语音和震动提醒。

这是研究原型，用来补充盲杖，不能替代它。**没有提醒不等于前方能走。** 显示 `UNKNOWN` 时，表示系统拿不准。

[快速开始](#快速开始) · [接硬件](docs/GLASSES_HARDWARE_ROUTE.md) · [录一段数据](docs/PHONE_DATA_CAPTURE.md) · [研究进展](docs/PROJECT_STATE.md) · [全部文档](docs/README.md)

![眼镜把彩色画面、距离和姿态通过无线网络发给手机，手机在本地处理并给出头部或身体区域的提醒。概念示意图。](docs/assets/brand/blindassist-showcase.svg)

## 现在可以做什么

打开 App 不会自动开始辅助。首页有三个入口，**“开始辅助”和“融合演示”用的不是同一套算法**。

| 你想做什么 | 在首页点哪里 | 怎么知道它在工作 |
| --- | --- | --- |
| 试基础提醒 | **开始辅助** | 用 H3 测距板时，即使屏幕有相机画面，提醒也只看测距结果。 |
| 看相机和测距结果如何配合 | **融合演示 → 开始演示** | 分别看头部（HEAD）、身体（BODY）和信号来源。最近 3 帧里至少 2 帧符合条件才确认报警。 |
| 留一段记录供回放 | **数据采集 → 开始采集** | 观察画面、8×8 距离网格和姿态读数，确认计数在增加。点“停止并保存”后可导出 ZIP。 |

第一次连接时，把手机和眼镜接入同一局域网，在[数据采集页](docs/PHONE_DATA_CAPTURE.md)点“自动寻找设备”。**H3 一次只接受一个连接。** 电脑还开着预览，或上一个页面没断开，手机就可能一直在等数据。

<details>
<summary>查看真实界面存档 · 2026-08-13 / v10.9.0</summary>

以下截图来自 S24 Ultra，展示已有主界面的交互风格；当前融合取景器已在 10.20.1 更新。

<table>
  <tr>
    <td align="center"><img src="docs/assets/ui/blindassist-master-feature-sm-s9280-2026-08-13.png" width="250" alt="功能页存档：开始辅助、行走任务与设备入口"></td>
    <td align="center"><img src="docs/assets/ui/blindassist-master-profile-sm-s9280-2026-08-13.png" width="250" alt="本地档案页存档：设备状态、版本与提醒偏好"></td>
    <td align="center"><img src="docs/assets/ui/blindassist-master-settings-sm-s9280-2026-08-13.png" width="250" alt="设置页存档：中英文、关怀模式、语音与震动开关"></td>
  </tr>
  <tr>
    <td align="center">功能入口</td>
    <td align="center">本地辅助档案</td>
    <td align="center">个性化反馈</td>
  </tr>
</table>

</details>

## 快速开始

**没有眼镜也可以先装 App，看首页和设置。** 手机需要 Android 8.0（API 26）或以上。Windows 开发环境用 Git、PowerShell 7、JDK 17 和 Android SDK Platform 37。

```powershell
git clone https://github.com/violetljj/blind-assist.git
Set-Location blind-assist
pwsh -NoProfile -File scripts/run_android_gradle.ps1 -PreflightOnly
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDebug
```

最后一条命令只生成 APK，不会自动安装。普通克隆的文件在 `app/build/outputs/apk/debug/app-debug.apk`。安装方法、找不到 APK 或环境检查失败时怎么办，见[中文快速开始](docs/QUICKSTART_ZH.md)。Linux 见 [English quick start](docs/QUICKSTART_EN.md)。

- **要演示融合提醒**：先按[硬件指南](docs/HARDWARE_OBSTACLE_DEMO.md#安装融合模型)准备兼容设备、本地运行库和模型，再装 `demo` 包。仅装 APK 不会下载融合模型。[现场演示顺序](docs/DEMO_GUIDE.md)
- **要录制或导出**：按[手机采集说明](docs/PHONE_DATA_CAPTURE.md)操作。ZIP 含原始画面，不要上传到公开仓库。
- **只改文档**：不需要 Android SDK。运行 `pwsh -NoProfile -File scripts/check_docs_index.ps1` 检查常用页面链接。

源码版本为 [10.20.1（64）](app/build.gradle.kts)。同一版本号下还在开发新功能，核对旧安装包时请看[更新记录](CHANGELOG.md)里的日期和构建类型。

## 想看代码或实验结果？

- [代码地图](docs/CODE_MAP.md)从首页按钮找到 Kotlin 实现。[独立应用](apps/README.md)里的实验不会随主 App 一起启动。
- [项目现状](docs/PROJECT_STATE.md)区分哪些功能能在手机上试、哪些只做过离线回放。[研究取舍](docs/CURRENT_DECISION.md)解释为什么有些指标提高了，仍没换掉默认算法。
- [脚本索引](scripts/README.md)收录构建和检查命令；[研究工具](tools/README.md)另行配置。数据、模型和运行结果放在 Git 忽略的 [`artifacts.local/`](docs/LOCAL_ARTIFACTS.md)。

## 一起改进

欢迎用中文或英文参与，尤其是 TalkBack、采集稳定性和文档。先看[贡献指南](CONTRIBUTING.md)和[适合新手的问题](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)。

可复现的问题请提 [Issue](https://github.com/violetljj/blind-assist/issues)，想法可以发到 [Discussions](https://github.com/violetljj/blind-assist/discussions)。涉及安全或隐私，请按[安全报告说明](SECURITY.md)私下反馈。

代码采用 [AGPL-3.0-only](LICENSE)。[模型卡](docs/MODEL_CARD.md) · [第三方声明](THIRD_PARTY_NOTICES.md) · [威胁模型](docs/THREAT_MODEL.md) · [维护规则](GOVERNANCE.md) · [维护自动化](docs/operations/CODEX_MAINTAINER_AUTOMATION.md)
