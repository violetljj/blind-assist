# Contributing to BlindAssist

We welcome contributions in Chinese or English. A useful first report can be as small as “TalkBack reads the same option twice” or “the APK is not in the directory the guide names.”

[English quick start](docs/QUICKSTART_EN.md) · [中文快速开始](docs/QUICKSTART_ZH.md) · [Code map](docs/CODE_MAP.md) · [Good first issues](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)

## Before you start

- Search [Issues](https://github.com/violetljj/blind-assist/issues) and the [docs](docs/README.md) first. Use [Discussions](https://github.com/violetljj/blind-assist/discussions) for early ideas. Open an issue before a broad change to architecture, models, permissions, alert rules or evaluation methods.
- For a bug, tell us which screen you used, the app version, what you did, what happened and what you expected. For a hardware issue, say which inputs were connected.
- **Report security and privacy issues [privately](SECURITY.md).** Do not post raw footage, private data, credentials, device identifiers or unredacted logs. Keep restricted datasets, proprietary SDK binaries, generated models and `artifacts.local/` out of Git.

See [governance](GOVERNANCE.md) for maintainer responsibilities and how decisions and conflicts are handled.

## Find the right place to make a change

The main Android app lives in `app/`, `feature/assist/` and `core/`. The [code map](docs/CODE_MAP.md) links screen actions to Kotlin files. [Standalone apps](apps/README.md) under `apps/` are separate experiments, demos and benchmarks. A change there does not automatically change what happens when someone taps **Start assist**.

Useful projects include improving TalkBack labels and focus order, testing alert timing and session cleanup, reproducing the build on a clean machine, and making experiment results easier to check.

## Check your change

Run `git diff --check` and the checks that cover your changes from the repository root. You do not need the Android SDK to edit documentation.

| What changed? | What to run or inspect |
| --- | --- |
| Documentation links | `pwsh -NoProfile -File scripts/check_docs_index.ps1` checks common pages. Also follow any new section links. |
| Repository layout, tracked files or storage paths | `pwsh -NoProfile -File scripts/check_repo_hygiene.ps1 -IncludeStructure` |
| Public project files or bundled model metadata | `pwsh -NoProfile -File scripts/check_open_source_readiness.ps1` |
| Model export or Android admission validators | `python -m unittest discover -s tools/contracts -p "test_*.py"` |
| Android code, resources, build settings or shared interfaces | Run the affected module's tests, lint and build. See the example below. |
| Behavior on a phone | Follow the [device checks](docs/DEVICE_REGRESSION.md) for the affected flow. Say explicitly if no device was available. |

For example, on Windows with PowerShell 7, JDK 17 and Android SDK Platform 37:

```powershell
pwsh -NoProfile -File scripts/run_android_gradle.ps1 -PreflightOnly
pwsh -NoProfile -File scripts/run_android_gradle.ps1 :app:testDebugUnitTest :app:lintDebug :app:assembleDebug
```

See [Linux instructions](docs/QUICKSTART_EN.md#linux) for the tasks used by CI and what still needs verification on a clean workstation.

## Report what the results mean

Keep `UNKNOWN` separate from “no obstacle.” Identify synthetic inputs, automatically generated labels and model-reviewed data. Keep failed runs and record which examples have already influenced your choices. Do not relax pass criteria after seeing results or describe a build, replay or benchmark as evidence of safe navigation. See the [research rules](docs/formal/RESEARCH_GOVERNANCE.md).

## Open a pull request

Keep one change per pull request and leave unrelated formatting and generated files out. Link the issue if there is one. Explain who benefits, whether the main app changes, which commands you ran and what passed, failed or remains untested.

By submitting a contribution, you agree that it is licensed under the repository's [AGPL-3.0-only license](LICENSE), unless a file clearly states another license.
