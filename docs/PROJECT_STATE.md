# BlindAssist 现在能做什么？

**手机已经能接收眼镜的数据，给出基础提醒，也能录下来回放。还没验证的是：人真正戴着眼镜走路时，能不能及时收到提醒，又不被频繁误报打扰。**

这个项目想补上盲杖不易探到的头部和身体前方障碍（cane-complementary）。看到 `UNKNOWN` 表示系统无法判断；没响也不代表能通行。

## 打开 App 能试什么？

[主应用](../app/build.gradle.kts)版本号仍是 **10.20.1（64）**。下表按当前源码写，旧 APK 即使版本号相同，也不一定有后来加的开关。见[更新记录](../CHANGELOG.md)。

| 首页入口 | 能做什么 | 要注意什么 |
| --- | --- | --- |
| [开始辅助](HARDWARE_OBSTACLE_DEMO.md#开始辅助) | 用 H3 测距，按偏好发出语音或震动提醒 | 使用当前 H3 固件时，画面只供预览，不参与这条路径的判断。 |
| [融合演示](HARDWARE_OBSTACLE_DEMO.md#融合演示) | 结合相机和测距数据，分别显示头部、身体区域的报警 | 需另装模型。默认用 DAV2-S；部署 UniDepth-S 后，可在停止演示时切换。 |
| [数据采集](PHONE_DATA_CAPTURE.md) | 录下彩色画面、距离和运动数据，保存后导出 ZIP | 已检查过实机录制文件；三路都有数据，不代表传感器在同一时刻采样。 |

**手边没有眼镜？** 可以先[安装调试包](QUICKSTART_ZH.md)，看首页和设置。要在手机上跑纯视觉实验，另看[独立应用](../apps/README.md)，不用在首页找模型开关。

## 研究进展和下一步

- **[实机融合](../research/active/hardware-bringup/CURRENT.md)**：回放同一段约 16 秒的空走廊，基础测距请求提醒 4 次，两个融合版本都是 0 次。横杆能不能早报，很受输入的姿态角影响。新加的[记录提醒对照](HARDWARE_OBSTACLE_DEMO.md#同一趟基础测距和融合各会提醒几次)可以同一趟比较两套判断，还没接眼镜实测。
- **[EgoGeom：测距与玻璃门](../research/active/egogeom-omni-v0/CURRENT.md)**：手机上测过 G2；G3.1 在照片里能发现更多玻璃门，但两段门开在侧边的录像也都触发了，暂不替换 G2。EgoGeom 有独立调试页，不是融合演示的第三个选项。
- **[EgoClear：只用相机](../research/active/egoclear-v0/CURRENT.md)**：在户外头戴录像的模拟评测中，超过一半的事件仍迟报或漏报。下一步要用独立演示 App 录下走廊和下台阶过程，逐段核对。
- **[无障碍体验](DEVICE_REGRESSION.md#无障碍回归矩阵)**：已有界面自动化用例；[检查记录](accessibility/DEFAULT_FLOW_AUDIT.md)里，TalkBack 和大字显示仍是 `NOT_TESTED`。

[为什么保留这些方案](CURRENT_DECISION.md) · [按任务找文档](README.md) · [按功能找代码](CODE_MAP.md) · [另一个工作区的毕设](WORK_LINES.md)

## 旧实验去哪了？

[提醒策略与多帧记忆](../research/active/walk-alert-r0/CURRENT.md)已于 2026-11-17 结束；[DTR 动态避障](../research/active/dtr-r0/CURRENT.md)保留旧结果（`DTR_R2_DYNAMIC_RETAINED`）；[L10 目标引导](../research/active/l10-r0/CURRENT.md)暂停（`L10_R0_PAUSED`）。

研究记录截至 2026-12-13。整理前原文见 Git `064d3435`，更早版本见 `243463f1`、`83fbc28a`。
