# BlindAssist

**English** | [简体中文](README.zh-CN.md)

**Could a phone warn you about a low beam that a cane might miss?** BlindAssist uses a wearable camera and range sensor to look for obstacles at head and body height. An Android phone processes the sensor data locally and can give spoken and vibration alerts.

BlindAssist is a cane-complementary research prototype, not a replacement for a cane. **Silence does not mean the way is clear.** `UNKNOWN` means the system cannot tell.

[Quick start](#quick-start) · [Connect hardware](docs/GLASSES_HARDWARE_ROUTE.md) · [Record a session](docs/PHONE_DATA_CAPTURE.md) · [Project status](docs/PROJECT_STATE.md) · [All docs](docs/README.md)

![Concept diagram: a wearable sends camera, range and motion data over a local network to an Android phone. The phone reports obstacles in the head and body zones.](docs/assets/brand/blindassist-showcase-en.svg)

## What you can do

Opening the app does not start a session. The home screen offers three separate modes. **Start assist does not run the fusion demo.**

| Goal | Home screen action | What to look for |
| --- | --- | --- |
| Try basic alerts | **Start assist** | With current H3 firmware, alerts use time-of-flight (ToF) range readings only, even when you see a camera preview. |
| Compare camera and range signals | **Fusion demo → 开始演示** | Check the HEAD and BODY zones and the source of each alert. Confirmation requires at least two of the last three frames. |
| Save a session for replay | **Collect RGB + ToF + IMU → 开始采集** | Watch the image, 8×8 range grid, motion readings and sample counts. Tap **停止并保存** to stop and save, then export a ZIP. |

Connect the phone and hardware to the same local network. On first use, tap **自动寻找设备** on the [capture screen](docs/PHONE_DATA_CAPTURE.md). **Only one app at a time can read from the H3 range board over TCP.** If the phone keeps waiting for data, close any desktop preview and end the previous session first.

<details>
<summary>View real interface snapshots · 2026-08-13 / v10.9.0</summary>

These S24 Ultra screenshots show the existing Chinese interface and interaction style. The fusion viewfinder was subsequently updated in 10.20.1.

<table>
  <tr>
    <td align="center"><img src="docs/assets/ui/blindassist-master-feature-sm-s9280-2026-08-13.png" width="250" alt="Archived feature page: start assistance, walking task and device entry points"></td>
    <td align="center"><img src="docs/assets/ui/blindassist-master-profile-sm-s9280-2026-08-13.png" width="250" alt="Archived local profile: device status, version and alert preferences"></td>
    <td align="center"><img src="docs/assets/ui/blindassist-master-settings-sm-s9280-2026-08-13.png" width="250" alt="Archived settings: language, care mode, speech and vibration controls"></td>
  </tr>
  <tr>
    <td align="center">Feature entry points</td>
    <td align="center">Local assistance profile</td>
    <td align="center">Personalized feedback</td>
  </tr>
</table>

</details>

## Quick start

**You can build the app and explore the home screen and settings without the wearable.** The app requires Android 8.0 (API 26) or later. On Windows, use Git, PowerShell 7, JDK 17 and Android SDK Platform 37.

```powershell
git clone https://github.com/violetljj/blind-assist.git
Set-Location blind-assist
pwsh -NoProfile -File scripts/run_android_gradle.ps1 -PreflightOnly
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDebug
```

This builds the APK but does not install it. A standard clone writes it to `app/build/outputs/apk/debug/app-debug.apk`. See the [developer quick start](docs/QUICKSTART_EN.md) for installation, alternate output paths, troubleshooting and Linux instructions.

- **Live fusion demo:** Follow the [hardware guide](docs/HARDWARE_OBSTACLE_DEMO.md#安装融合模型) to prepare compatible hardware, runtime libraries and models before installing the `demo` build. Installing the APK alone does not download the fusion models. [Presentation guide](docs/DEMO_GUIDE.md)
- **Recording:** Follow the [capture guide](docs/PHONE_DATA_CAPTURE.md). Exported ZIPs contain raw images. Keep them out of public issues and commits.
- **Docs only:** Run `pwsh -NoProfile -File scripts/check_docs_index.ps1` to check links on frequently used pages. No Android SDK required.

The [source version](app/build.gradle.kts) is **10.20.1 (64)**. New features can land before the version changes. Check the [changelog](CHANGELOG.md) for the date and build type when comparing installed APKs.

## Code and research

The [code map](docs/CODE_MAP.md) traces home screen actions to Kotlin files. [Standalone apps](apps/README.md) run independently of the main app. See the [script index](scripts/README.md) for build commands and [research tools](tools/README.md) for optional setup. Keep datasets, models and results in the ignored [`artifacts.local/` directory](docs/LOCAL_ARTIFACTS.md).

Most hardware and research notes are in Chinese. [Project status](docs/PROJECT_STATE.md) separates device checks from offline results. [Research decisions](docs/CURRENT_DECISION.md) explain which experiments changed the app and which did not.

| Question | Start here |
| --- | --- |
| How do we estimate distance and spot glass with or without a range sensor? | [EgoGeom-Omni](research/active/egogeom-omni-v0/CURRENT.md) |
| How often does a camera-only model warn too late? | [EgoClear](research/active/egoclear-v0/CURRENT.md) |
| What have we tested on a phone with the wearable? | [Hardware and fusion](research/active/hardware-bringup/CURRENT.md) |
| What did earlier experiments rule out or leave open? | [DTR baselines](research/active/dtr-r0/CURRENT.md) · [Alert timing and memory (closed)](research/active/walk-alert-r0/CURRENT.md) · [L10 (paused)](research/active/l10-r0/CURRENT.md) |

## Contribute

We welcome contributions in Chinese or English, especially on TalkBack support, capture reliability and documentation. Read the [contribution guide](CONTRIBUTING.md) or pick a [good first issue](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22).

Report reproducible bugs in [Issues](https://github.com/violetljj/blind-assist/issues) and share ideas in [Discussions](https://github.com/violetljj/blind-assist/discussions). Report security or privacy issues [privately](SECURITY.md).

Code: [AGPL-3.0-only](LICENSE). [Model card](docs/MODEL_CARD.md) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Threat model](docs/THREAT_MODEL.md) · [Governance](GOVERNANCE.md) · [Maintainer automation](docs/operations/CODEX_MAINTAINER_AUTOMATION.md)
