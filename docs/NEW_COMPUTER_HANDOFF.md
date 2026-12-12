# 换一台 Windows 电脑，怎么接着做

只改文档，按[快速开始](QUICKSTART_ZH.md)取源码就够了。做 Android 开发，先让这台电脑能打出调试包。
要接着做实验，再恢复对应的数据和工具，不必把整台旧电脑搬过来。

## 源码与 Android 环境

安装 Git、PowerShell 7、JDK 17 和 Android SDK Platform 37。接手机需要 SDK Platform-Tools；
校验 APK 还要装 SDK Build-Tools。先看看[仓库约定](../AGENTS.md)和[项目进展](PROJECT_STATE.md)。

```powershell
git clone https://github.com/violetljj/blind-assist.git
Set-Location blind-assist
git status --short --branch
```

新克隆应在 `master`，没有本地改动。若用的是已有工作区，直接进仓库看 `git status --short`，别覆盖现有配置。

1. **确认文件存到哪里。** 普通克隆用默认目录即可。若要沿用外置数据盘，先按[本地产物说明](LOCAL_ARTIFACTS.md)确认 `artifacts.local/` 指向正确目录，再启动构建或下载。不同电脑不一定使用相同盘符。
2. **让脚本找到 JDK。** 把 `JAVA_HOME` 指向 JDK 17 根目录，不是 `bin`。有多个版本时可以用 `BLINDASSIST_JAVA_HOME` 指定项目要用的那个。
3. **告诉 Gradle SDK 在哪。** 在仓库根目录的 `local.properties` 中填写 `sdk.dir`，替换示例中的用户名和路径。若已设置 `BLINDASSIST_ANDROID_SDK_ROOT`，两处要指向同一目录。

```properties
sdk.dir=C\:\\Users\\<your-user>\\AppData\\Local\\Android\\Sdk
```

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 -PreflightOnly
```

输出 `ENVIRONMENT_READY` 后，核对 `java_home`、`android_sdk_root` 和 `compile_sdk`。
如果报 `ENV_BLOCKED`，先修复点名的路径、平台组件或 Gradle 下载问题。预检本身不生成 APK。

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDebug
```

看到 `GRADLE_COMMAND_COMPLETE: exit_code=0` 后，按[快速开始的路径表](QUICKSTART_ZH.md#在-windows-上生成调试包)找包。做到这里就可以开发主应用了，不需要 Python、数据集或个人 Codex 配置。

## 手机与交付

换电脑后，即使源码完全一样，新生成的调试签名也可能不同。按[真机检查](DEVICE_REGRESSION.md)确认目标手机、安装包和版本。签名冲突时不要直接卸载，手机里可能有尚未导出的录制。

现场演示看[硬件演示指南](HARDWARE_OBSTACLE_DEMO.md)。要交付或保留里程碑，看[发布与验证](RELEASE_AND_VERIFICATION.md)和 [APK 归档策略](APK_ARCHIVE.md)。原始 APK 留在外部归档，`releases/apk/` 只收小型记录。

## 本地工具与研究资料

**只有要复现实验时才需要这一节。** 不要照搬旧电脑的 SDK、虚拟环境或缓存。已有 `config/local.toml` 就直接编辑；没有再复制[配置模板](../config/local.example.toml)：

```powershell
if (-not (Test-Path -LiteralPath 'config/local.toml')) {
    Copy-Item -LiteralPath 'config/local.example.toml' -Destination 'config/local.toml'
}
```

例如要复查 DTR 结果，把 `research_python` 填成能运行该实验的 Python 路径，再检查：

```powershell
pwsh -NoProfile -File tools/ba.ps1 doctor research-dtr-r0
```

看到 `PASS research-dtr-r0` 表示脚本找到了所需的 DTR 源文件、Python 3.11+ 和可用的 CUDA 环境。核对输出的 `python:` 和 `output:`，确认用的是预期的解释器和结果目录。
这个配置下 `pwsh -NoProfile -File tools/ba.ps1 setup research-dtr-r0` 运行同一项检查，不会替你安装依赖，也不必两条都跑。缺工具时看[研究计算环境](HOST_RESEARCH_COMPUTE.md)。

`local.properties` 和 `config/local.toml` 不提交。数据、模型、下载、实验结果和临时文件都放在 `artifacts.local/` 下。按[备份与恢复说明](operations/CRITICAL_EVIDENCE_BACKUP.md)核对清单、哈希和来源。复制一份用过的数据不会让它重新变成未见测试集。其他任务见[文档导航](README.md)。
