# BlindAssist community launch kit

Use this page to prepare a post or a captioned demo, not as a record of something already published. The original material dates to 2026-08-13. Check the current [app behavior](PROJECT_STATE.md), replace placeholders and verify the channel rules before posting.

## Positioning

**One sentence:** BlindAssist is an open Android project that asks how a phone could warn someone about obstacles a cane might miss.

**Contributor invitation:** Can you follow the app with TalkBack, reproduce the build on Linux or explain a late alert? A concrete report is more useful than a star.

**Public value:** We want to make accessibility engineering easier to study and improve. This supports the aims of UN SDG 10, Reduced Inequalities. It is a goal, not a measured social or user outcome.

## Reusable visuals

### Stable Android architecture

![BlindAssist stable Android architecture](assets/community-architecture.svg)

Download or link [the architecture SVG](assets/community-architecture.svg). It
shows stable module responsibility and keeps research or benchmark apps isolated
from the default app.

### Evidence-to-authority boundary

![BlindAssist evidence-to-authority boundary](assets/evidence-authority-boundary.svg)

Download or link [the evidence boundary SVG](assets/evidence-authority-boundary.svg).
A successful build does not tell us how well an alert works on a phone or how a person will respond to it.

## What the public project can and cannot claim

### It can demonstrate

- A Kotlin and Compose app with separate basic range alerts, recording and fusion screens. [Watch for differences between modes](DEMO_GUIDE.md).
- On-device camera inference where enabled. With H3 firmware, **Start assist** uses range data even if a camera preview is visible.
- How to check the version and identity of a packaged model, repeat a test or investigate an experiment that failed.
- What the interface does when the system cannot tell whether an obstacle is present (`UNKNOWN`).

### It cannot currently claim

- certified navigation, obstacle avoidance, medical benefit, or mobility safety;
- replacement of a white cane, guide dog, orientation and mobility training, or
  human judgment;
- target-user effectiveness merely from a build, screenshot, benchmark, model
  metric, synthetic sample, or model-reviewed label;
- that experimental models or benchmark apps are part of the released default
  experience;
- broad Linux workstation support until clean-host reports close the documented
  portability gap.

## Three contribution calls

These three examples come from the original campaign. Check their status and use the live queue below to find open work:

1. [Add regression fixtures for the community documentation entry pages](https://github.com/violetljj/blind-assist/issues/27).
2. [Extend the deterministic bilingual accessibility-string guard](https://github.com/violetljj/blind-assist/issues/28).
3. [Add round-trip tests for every daily usage preset](https://github.com/violetljj/blind-assist/issues/29).

The canonical queue is the
[`good first issue` search](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22).
Each issue must name exact files, acceptance criteria, commands, forbidden scope,
and estimated effort. If a post is older than the issue state, the issue wins.

## Real-device demo contract: 60–90 seconds

Do not publish a simulated, edited, or old recording as a current real-device
demo. Record a fresh session on a named Android device and released commit/tag.

### Capture checklist

- Use a scene that contains no faces, private documents, precise location, voices,
  or bystander data.
- Show the device model, Android version, app tag or commit, and whether the input
  comes from H3 range data, the Atom/H3 fusion demo, CameraX or another named source.
- Keep the system status bar visible unless it exposes private data.
- Record one continuous take; cuts may shorten loading only and must not hide a
  failure or replace the model output.
- Add burned-in captions. Keep natural app audio optional and avoid claiming that
  speech timing proves safety.
- End on the prototype limitation and contributor invitation.

### Shot list and voice-over

| Time | Screen | Voice-over / caption |
| --- | --- | --- |
| 0–8 s | Device, app commit and connected boards | “Can a phone warn about obstacles a cane might miss? Here's what our prototype does today.” |
| 8–22 s | Launch the app and tap Start assist | “Opening the home screen doesn't start the sensors. This button starts a session.” |
| 22–45 s | With the sensor still, move a box into view; show the actual reading and response | “You can see the camera view. In this mode the alert comes from the range sensor, not the image.” |
| 45–60 s | End the session and show a related test or report | “A response to this box doesn't tell us how often the phone will miss a real obstacle.” |
| 60–78 s | One open issue | “We'd like help checking what TalkBack announces when the connection drops.” |
| 78–90 s | Limitation card | “This is a research prototype. It cannot replace a cane, guide dog, mobility training or judgment.” |

### Required public metadata

Publish the video with device model, Android version, repository commit/tag, date,
input route, whether speech/vibration was enabled, edits made, and a link to the
limitations section. A video is interface and device-path evidence only; it is not
user-outcome or safety evidence.

Fill this card before recording and publish it next to the video:

```text
Device model:
Android version:
BlindAssist commit or tag:
Recording date (UTC):
Input route: H3 range / Atom + H3 fusion / CameraX / other (specify)
Speech enabled: yes / no
Vibration enabled: yes / no
Video edits: none / loading-only cuts described here
Limitations: https://github.com/violetljj/blind-assist/blob/master/docs/COMMUNITY_LAUNCH_KIT.md#what-the-public-project-can-and-cannot-claim
```

## Pre-publication checklist

- The Quick Start commands pass on the environment claimed in the post.
- The demo metadata is complete and the file is accessible with captions.
- The remaining `[DEMO_URL]` placeholders are replaced with one public,
  captioned, metadata-complete real-device recording.
- The linked issues remain open and unassigned.
- No screenshot, log, path, device identifier, token, or media leaks private data.
- The post asks for review, reproduction, or contribution—not coordinated stars.
- The channel's current rules have been checked on the day of posting.

## Channel copy

### V2EX · 分享创造

**Title:** 画面里有障碍，手机为什么没响？我把眼镜避障原型开源了

**Body:**

> 眼镜上的相机还在传画面，测距板却断了。这时，手机应该说什么？
>
> 我在西安电子科技大学广州研究院读研期间做了 BlindAssist。打开“开始辅助”，你能看到相机画面，但用现在的硬件，决定要不要提醒的是测距板。板子掉线后，哪怕预览丝毫不卡，也不能让人把安静理解成前面没东西。
>
> 我把 Android 代码、真机检查方法和没奏效的实验都放到了仓库。想请用 TalkBack 的开发者帮忙听听，断线和恢复时的提示够不够清楚。没有眼镜也可以试试构建，告诉我哪一步没跑通。
>
> [中文快速开始](https://github.com/violetljj/blind-assist/blob/master/docs/QUICKSTART_ZH.md) · [适合第一次参与的问题](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)
>
> 设备演示：[DEMO_URL]
>
> 目前是研究原型，不能代替盲杖、导盲犬、出行训练或个人判断。

If the post is primarily promotional rather than a technical “show and tell,” use
V2EX's promotion area instead of disguising it as discussion.

### Reddit · r/androiddev monthly showcase

**Title:** BlindAssist — how should an Android app announce a lost sensor connection?

**Body:**

> I'm a graduate student building a Kotlin/Compose prototype for obstacle alerts. Our camera and range sensor stream independently. In the basic alert mode, a perfectly smooth camera view can outlive the distance readings that drive alerts.
>
> I'd especially like feedback on how we expose that change to TalkBack users without repeating the warning on every frame. The repo includes the Compose screens, tests and notes on what we haven't tried on a phone yet.
>
> Quick start: https://github.com/violetljj/blind-assist/blob/master/docs/QUICKSTART_EN.md
>
> 60–90 second real-device demo: [DEMO_URL]
> Good first issues: https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22
>
> I would value feedback or contributors in TalkBack/Compose accessibility, on-device ML, Linux build reproducibility, and evaluation tooling. BlindAssist is a research prototype, not a certified mobility device.

Post this only in the current monthly showcase or another thread whose rules allow
self-promotion.

### Show HN

**Title:** Show HN: BlindAssist – Android obstacle alerts from a wearable range sensor

**Text:**

> I built BlindAssist to investigate how a phone could warn about obstacles above cane height. It receives sensor readings over a local network and processes them on the phone.
>
> One experiment tried keeping a short memory of obstacles. In simulation it reduced late alerts, but the simulated system could keep warning about pedestrians who had already moved away. We kept the experiment and its failure analysis in the repository, not in the default app.
>
> You can build the app without the wearable. The live sensor demo needs the hardware. Demo: [DEMO_URL]. Build instructions: https://github.com/violetljj/blind-assist/blob/master/docs/QUICKSTART_EN.md
>
> I'd welcome feedback on accessible alerts and reproducible evaluation. This is a research prototype, not a substitute for mobility aids or training.

Do not submit to Show HN until the English Quick Start and real-device demo URLs
work without sign-in.

### 掘金 / 知乎 technical article

Recommended title: **眼镜还在传画面，为什么手机不再提醒？从一次断线看 Android 避障原型的设计**

从两块板独立传数据讲起。先画出“开始辅助”和“融合演示”怎么用这些数据，再讲断线后界面和语音怎么变化。给出复现步骤、安装包版本和一次不理想的结果。最后指出哪一项还没在真机上试过，不要把模型分数写成用户体验。

### Accessibility / Android awesome-list pull request

Use the list's own contribution format. A suitable description is:

> [BlindAssist](https://github.com/violetljj/blind-assist) — an AGPL-3.0 Android research prototype for obstacle alerts, with Compose accessibility tests, model details and reports of both successful and failed experiments.

Submit only where the list accepts active open-source Android projects in this
scope. One normal pull request to one well-matched list is better than bulk
submissions.

### Ovio submission fallback email

Use this only when the public project-submission form is unavailable. Send it
from a working contact address to `hello@ovio.org`.

**Subject:** Project submission: BlindAssist Android accessibility research prototype

> Hello Ovio team,
>
> I maintain BlindAssist, an open-source Android research prototype for on-device assistive perception, accessible feedback, and reproducible evaluation:
> https://github.com/violetljj/blind-assist
>
> The repository has a contributor guide and bounded newcomer tasks with exact files, acceptance criteria, validation commands, forbidden scope, and effort estimates:
> https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22
>
> I attempted to use the Ovio project-submission form, but its request failed before the site confirmed receipt. Would you consider adding BlindAssist to the contributor-friendly project portfolio, or advise on the current submission path?
>
> BlindAssist is a research prototype and does not claim certified mobility safety or replace established mobility aids, training, or human judgment.
>
> Regards,
> Junjie Lai (`violetljj`)

### Lab, research institute, or course group

> 我在做一个用眼镜和 Android 手机提醒前方障碍的开源原型，想找同学帮忙试两件事：开着 TalkBack 能不能顺利开始、结束辅助？换一台电脑能不能按说明把 App 编译出来？发现问题时，能说清卡在哪一步就很有帮助。也欢迎补测试、核对模型来源或直接提 PR。不需要集体点星，也不需要上路试用。[看看有哪些任务](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22)

English version:

> I'm looking for help testing an open Android research prototype called BlindAssist. Can you start and stop a session with TalkBack? Can you build the app on a clean machine? A report of exactly where you got stuck is useful, as are tests, documentation fixes and reviews of model sources. There's no need to use the app for walking or to star the project. [Find a task](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22).

## English technical article draft

### When the picture is live but the range sensor is not

A camera keeps streaming. A box is plainly visible on screen. The range sensor stops sending updates. What should the phone tell someone who can't see that screen?

BlindAssist is an Android research prototype. Its two boards send different signals over a local network. The distinction matters because a live preview can look reassuring even when the phone has lost the information it needs to give a warning.

#### 1. Follow the button, not the preview

Tap **Start assist** and the app opens the hardware screen. With H3 firmware it uses range measurements for alerts. The camera supplies a preview. **Fusion demo** is a different screen that needs additional models and combines range and camera signals. The [code map](https://github.com/violetljj/blind-assist/blob/master/docs/CODE_MAP.md) links both buttons to their implementations.

#### 2. Treat missing information as a state

The phone can tell how long it has been since it received a reading. It cannot use that clock alone to tell when another device sampled it. When readings go stale, the system must stop relying on the last one. The important distinction for the listener is between “no alert right now” and “I can no longer tell.”

A Compose test can check the semantics of a control. To find out whether the transition makes sense when spoken, someone has to listen to TalkBack during that transition.

#### 3. Check what an improvement costs

In a [simulation of 373 events](https://github.com/violetljj/blind-assist/blob/master/research/active/walk-alert-r0/CURRENT.md), keeping a grid of recent obstacles reduced late warnings from 75 to 37 at the same distance threshold. False alerts rose from 22.6 to 70.1 per simulated kilometer. A pedestrian could leave the scene while a previous observation kept generating alerts. We did not adopt that grid.

#### 4. Show what the test actually checked

A file hash identifies the detector bundled in an APK. A build confirms that the code compiles. A recording shows what happened on a particular phone. None tells us how often a blind pedestrian would get a useful warning in time. The prototype cannot replace a cane, guide dog, orientation and mobility training or human judgment.

#### 5. Try one thing

Follow the [quick start](https://github.com/violetljj/blind-assist/blob/master/docs/QUICKSTART_EN.md) on a clean machine. If something breaks, tell us which command failed and on what setup. For a small code change, start with [an open issue](https://github.com/violetljj/blind-assist/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22).

## Maintainer follow-through

After a contribution merges, thank the author in the relevant release notes,
invite them to one bounded follow-up issue, and review their next contribution
promptly. Access follows the objective ladder in [GOVERNANCE.md](../GOVERNANCE.md),
never a request for stars or informal group membership.
