# Get started with BlindAssist

[简体中文](QUICKSTART_ZH.md) · [New Windows computer](NEW_COMPUTER_HANDOFF.md) · [Install an APK on a phone](DEVICE_REGRESSION.md)

**Editing docs?** You need Git and PowerShell 7, not the Android SDK.
**Want to try the home screen?** Build a debug APK. You can build it without
a phone, wearable, research dataset or release key. The first run may take a
while to download Gradle and dependencies.

## Get the source

```bash
git clone https://github.com/violetljj/blind-assist.git
cd blind-assist
git status --short --branch
```

A fresh clone should show `master` with no changed files. If you already have a
checkout, run the commands below from its root.

## Check a documentation change

```powershell
git diff --check
pwsh -NoProfile -File scripts/check_docs_index.ps1
```

Expect no output from the first command and `Documentation index check passed`
from the second. The script checks local paths on selected pages. Open any new
section links and external links yourself. If you changed project governance or
the public model inventory, also run
`pwsh -NoProfile -File scripts/check_open_source_readiness.ps1`.

## Windows

Install JDK 17 and Android SDK Platform 37. In PowerShell 7, check the toolchain:

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 -PreflightOnly
```

Once you see `ENVIRONMENT_READY`, build the APK:

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:assembleDebug
```

Look for `GRADLE_COMMAND_COMPLETE: exit_code=0`, then [locate the APK](#find-the-apk).

- `ENV_BLOCKED`: check the JDK, SDK or Gradle download named in the message.
  The [Windows setup guide](NEW_COMPUTER_HANDOFF.md) lists the path settings.
- `GRADLE_COMMAND_FAILED`: the environment check passed. Scroll up to the
  failing Gradle task and its error.

If you changed the main app, run the relevant unit tests and lint checks:

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:testDebugUnitTest :app:lintDebug
```

## Linux

With JDK 17 and Android SDK Platform 37 available, run these app tasks from
[Android CI](../.github/workflows/android.yml):

```bash
chmod +x ./gradlew
./gradlew --max-workers=2 \
  "-Dorg.gradle.jvmargs=-Xmx2048m -Dfile.encoding=UTF-8" \
  :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
```

Look for `BUILD SUCCESSFUL`. The Windows checks were verified on 2026-10-15.
The CI configuration is not a clean Linux workstation test. See
[Linux setup #26](https://github.com/violetljj/blind-assist/issues/26) and
[macOS setup #7](https://github.com/violetljj/blind-assist/issues/7) for the
remaining checks. If setup fails, include your OS, architecture, JDK, SDK
packages, command and error, after removing private information.

## Find the APK

| Checkout | Debug APK |
| --- | --- |
| Ordinary clone | `app/build/outputs/apk/debug/app-debug.apk` |
| `artifacts.local/` links to external storage | `artifacts.local/work/gradle-build/app/outputs/apk/debug/app-debug.apk` |

## Try it on a phone

Use Android 8.0 or later. Enable USB debugging, connect the phone and approve
the prompt. With SDK Platform-Tools on your path, run `adb devices -l` and check
that only the intended phone is listed as `device`. For an ordinary clone:

```sh
adb install -r app/build/outputs/apk/debug/app-debug.apk
```

After `Success`, launch BlindAssist and finish or skip the guide. You can check
the home screen without a wearable. **Start assist** opens the hardware screen,
not the phone camera. If installation fails, do not uninstall to force an update:
that would erase app data. See the [device guide](DEVICE_REGRESSION.md).
A live fusion demo needs a separate `demo` build, compatible hardware and
matching models. See the [hardware guide](HARDWARE_OBSTACLE_DEMO.md).

## Make your first contribution

Read [CONTRIBUTING.md](../CONTRIBUTING.md), then comment on a
[good first issue](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
before starting. Stick to the files and checks listed there. In your pull request,
explain what passed, what you could not test and whether the default app changes.
Discuss changes to bundled models, permissions, alerts, signing, research rules
or default behavior first.

See the [code map](CODE_MAP.md) for other modules and [governance](../GOVERNANCE.md)
for review and maintenance roles. Ask questions in
[Discussions](https://github.com/violetljj/blind-assist/discussions). Report
security and privacy issues [privately](../SECURITY.md). Keep raw footage,
device logs, private data, credentials, restricted datasets, SDK binaries, APKs
and `artifacts.local/` out of Git.

BlindAssist is a research prototype. `UNKNOWN` means the system could not tell,
not that the path is clear. Builds, simulations and benchmarks do not establish
safe navigation. See the [research rules](formal/RESEARCH_GOVERNANCE.md).
