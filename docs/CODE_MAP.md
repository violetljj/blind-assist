# Code map · 从界面找到代码

[Build the app](QUICKSTART_EN.md) · [中文快速开始](QUICKSTART_ZH.md) · [All guides](README.md) · [Scripts](../scripts/README.md)

## 从首页按钮开始 / Home screen

先看 [FeatureScreen](../core/ui/src/main/java/com/linnan/blindassist/ui/compose/FeatureScreen.kt) 怎么画按钮，再看 [MainActivity](../app/src/main/java/com/linnan/blindassist/MainActivity.kt) 把点击交给谁。按钮里的 `onOpenCamera` 这个名字容易误导：现在点“开始辅助”打开的是硬件辅助页，不是手机相机。

| Screen | Where to start | Follow the data |
| --- | --- | --- |
| 开始辅助 · Start assist | [HardwareDemoActivity](../app/src/main/java/com/linnan/blindassist/HardwareDemoActivity.kt) | [H3 range input](../core/device/src/main/java/com/linnan/blindassist/device/glasses/H3RangeAdapter.kt) · [Local model and fallback](../core/device/src/main/java/com/linnan/blindassist/device/glasses/HardwareLocalRuntime.kt) |
| 融合演示 · Fusion demo | [MobileFusionActivity](../app/src/main/java/com/linnan/blindassist/MobileFusionActivity.kt) · [Screen and switches](../app/src/main/java/com/linnan/blindassist/MobileFusionScreen.kt) | [Input timing](../app/src/main/java/com/linnan/blindassist/MobileFusionInputBuffer.kt) · [Fusion and confirmation](../app/src/main/java/com/linnan/blindassist/MobileFusionSession.kt) · [Demo rules and feedback](../app/src/main/java/com/linnan/blindassist/MobileFusionDemo.kt) |
| 数据采集 · Collect RGB + ToF + IMU | [PhoneCaptureActivity](../app/src/main/java/com/linnan/blindassist/PhoneCaptureActivity.kt) · [Screen and buttons](../app/src/main/java/com/linnan/blindassist/PhoneCaptureScreen.kt) | [Connection and recording](../core/device/src/main/java/com/linnan/blindassist/capture/PhoneCaptureController.kt) · [Files](../core/device/src/main/java/com/linnan/blindassist/capture/PhoneCaptureStore.kt) · [Background ZIP export](../app/src/main/java/com/linnan/blindassist/CaptureExportService.kt) |
| 设置 · Settings | [SettingsScreen](../core/ui/src/main/java/com/linnan/blindassist/ui/compose/SettingsScreen.kt) | [Preferences and UI state](../feature/assist/src/main/java/com/linnan/blindassist/ui/BlindAssistViewModel.kt) |

**A camera preview does not mean camera-based alerts.** With H3 firmware, Start assist uses range readings. Camera-based assist and offline replay use the [session controller](../feature/assist/src/main/java/com/linnan/blindassist/runtime/AssistRuntimeController.kt), [risk analysis](../core/assist/src/main/java/com/linnan/blindassist/risk/RiskAnalyzer.kt) and [feedback planner](../core/assist/src/main/java/com/linnan/blindassist/feedback/FeedbackPlanner.kt). The fusion demo has its own alert rules.

## 实验代码在哪里？ / Experiments

| Experiment | Implementation | What was tested? |
| --- | --- | --- |
| Atom camera and phone fusion | [Preview](../app/src/main/java/com/linnan/blindassist/vision/AtomPreviewPixels.kt) · [DAV2](../app/src/main/java/com/linnan/blindassist/vision/Dav2DepthRuntime.kt) · [UniDepth](../app/src/dav2Snpe/java/com/linnan/blindassist/vision/UniDepthSnpeRuntime.kt) | [Hardware and calibration](../research/active/hardware-bringup/CURRENT.md) |
| EgoGeom, **debug only** screen | [Phone camera and IMU](../app/src/debug/java/com/linnan/blindassist/debug/EgoGeomWearableDemoActivity.kt) · [QNN runtime](../app/src/dav2Snpe/java/com/linnan/blindassist/vision/EgoGeomQnnRuntime.kt) · [Temporal geometry](../core/vision/src/main/java/com/linnan/blindassist/vision/egogeom/EgoGeomTemporalBevV3.kt) · [Risk engine](../core/vision/src/main/java/com/linnan/blindassist/vision/egogeom/EgoGeomWearableRiskEngine.kt) | [EgoGeom-Omni](../research/active/egogeom-omni-v0/CURRENT.md) |
| EgoClear, **separate app** | [EgoClearDemoActivity](../apps/demos/egoclear-demo-app/src/main/java/com/linnan/blindassist/egoclear/demo/EgoClearDemoActivity.kt) | [Camera-only alerts](../research/active/egoclear-v0/CURRENT.md) |

Earlier studies: [DTR baselines](../research/active/dtr-r0/CURRENT.md) · [Alert timing and memory (closed)](../research/active/walk-alert-r0/CURRENT.md) · [L10 destination guidance (paused)](../research/active/l10-r0/CURRENT.md). For files no longer in the checkout, use the [history index](history-index.md).

## 模块和测试 / Android modules

[settings.gradle.kts](../settings.gradle.kts) maps Gradle module names to directories. [app/build.gradle.kts](../app/build.gradle.kts) defines the main app's versions, build types, optional runtimes and dependencies.

| Directory | What belongs here |
| --- | --- |
| `app/` | Application entry points, manifest, packaged assets, hardware screens and fusion sessions |
| `feature/assist/` | Assist sessions, navigation and preferences |
| `core/assist/` | Risk, guidance and feedback decisions |
| `core/vision/` | Detection, image processing and EgoGeom calculations |
| `core/device/` | Camera, sensor and network adapters; recording and storage |
| `core/ui/` | Shared UI state, Compose screens and controls |
| `core/ustrf/` | Experimental geometry, risk fields and traces |
| [apps/](../apps/README.md) | Separate demos, small device tests, benchmarks and candidate apps |

Look for unit tests in the module's `src/test/` and device tests in `src/androidTest/`. For example, after changing a calculation in `core/vision/`:

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :core:vision:testDebugUnitTest
```

For behavior that depends on a phone, use the [device guide](DEVICE_REGRESSION.md). To check a recording, follow the [capture guide](PHONE_DATA_CAPTURE.md).

## 其他目录 / Other directories

- [scripts/](../scripts/README.md): Android, release and repository checks. [tools/](../tools/README.md): environment checks, data and research commands. [scripts/research/](../scripts/research/README.md): shared experiment helpers.
- [config/](../config/README.md): configuration examples, dependency lists and the public asset manifest. Keep local overrides out of Git.
- `research/active/`: code, protocols and results by topic. Start with the [current decisions](CURRENT_DECISION.md). [research/knowledge/](../research/knowledge/README.md) indexes papers and past attempts.
- `experiments/`: [historical milestones](../experiments/index.jsonl) and collection plans such as [City](../experiments/city-field/README.md).
- `data/`: policies and dataset summaries. Keep datasets, model files, caches and run outputs under [`artifacts.local/`](LOCAL_ARTIFACTS.md).
