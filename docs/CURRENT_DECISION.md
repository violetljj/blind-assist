# 哪些避障方案值得继续试？

**首页“开始辅助”仍用 H3 基础测距。** 下面三项研究都在探索阶段（`EXPLORE`）。能估准距离，不一定能及时提醒；在手机上跑得快，也不代表误报少。[手机上能用什么](PROJECT_STATE.md) · [毕设工作区](WORK_LINES.md)

## 相机和测距一起用：保留 UniDepth 选项，默认仍用 DAV2-S

[方向 A](../research/active/hardware-bringup/DIRECTION_A_APP_INTEGRATION_20261118.md)先用 ToF 读数校正 UniDepth-V2-S 估出的距离。读数不够时，改用地面和安装高度估算；还算不出就沿用上一次的比例。没有可用的比例时，相机这一路不给距离。

- [SANPO 胸前录像](../research/active/hardware-bringup/DIRECTION_A_CONFIRM_SANPO_CHEST_20261117.md)用了 **138 段、1,969 帧**，测距信号由程序模拟。在两种方案都有输出的 1,452 帧里，低矮和躯干区域的平均相对深度误差从 7.5% 降到 4.3%。整套方案通过了预定比较，但缺少足够的障碍样本来单独判断地面校正有没有用。
- 手机上回放了 5 段旧录像。只有 2 段能比较躯干距离，新方案与 ToF 读数的差值中位数分别为 2 厘米（22 帧）和 3 厘米（39 帧）。**ToF 本身就参与校正，这不是独立测出的精度。** 下一步要戴上眼镜，检查三路数据实时传入时的表现。

## 头戴测距和玻璃：保留 v4.1，下一轮试 G3.1

路上没东西，[测距模型 v4.2](../research/active/egogeom-omni-v0/CURRENT.md)有时仍会判断近处有障碍。手机上测过的组合仍是 **v4.1 + G2**，不是 G3.1。

[玻璃门对照](../research/active/egogeom-omni-v0/README.md#为什么先试-g31-识别玻璃门)中，按同一阈值和朝向条件，正前方有玻璃门的 495 张图片里，G2 触发 324 次，G3 触发 492 次，G3.1 触发 490 次。换成 G3.1，玻璃门只少检出 2 张，另两组街景里却少触发了 22 次（共 670 帧）。街景也有真玻璃，触发率不能直接当误报率。

[录像模拟](../research/active/egogeom-omni-v0/cane_blind_band_probe/CAMERA_IMU_OPT_TOF_ARCHITECTURE.md)还暴露了另一处问题：各设备共用阈值时，把画面运动和陀螺仪数据也算进去，及时提醒从 45/365 增至 63/365，单看中高处却是 **0/276**。分母是危险片段与模拟行人的组合数。下一步要单独看悬空障碍和无框玻璃门，不能只看总数。

## 只用相机：继续试 EgoClear v14，同时看迟报和误报

[四组离线评测](../research/active/egoclear-v0/PHASE20_FRESH_UNSEEN_BLIND_PROBE_20261122.md)中，取 SANPO-Real 的 27 段头戴录像，固定阈值 0.50。按模拟的步速和反应时间，有 117 次本来来得及停下：

| 模型 | 迟报或漏报（越少越好） | 每公里误报帧数（不是播报次数） |
| --- | ---: | ---: |
| v11 | 78/117（66.7%） | 37.5 |
| v14 | 64/117（54.7%） | 112.6 |

v14 少了 14 次迟报或漏报，误报帧数却约为原来的 3 倍。低机位也容易误报，保留 v6.6 作对照。下一步用[独立演示 App](../research/active/egoclear-v0/CURRENT.md)录制手持视频，核对提醒时机。

## 哪些做法没采用？

- [实机研究](../research/active/hardware-bringup/CURRENT.md)保留原有 D8 横管提醒和 0.2 秒转向预测。试过一种办法，想让人走过横管后不再听到报警，结果横管还在眼前，提醒就停了。针对低矮障碍和转向的新办法，也没能在不增加风险的前提下稳定地提早提醒。
- [多帧记忆实验](../research/active/walk-alert-r0/MEMORY_OCC_RESULT_20261117.md)已关闭。同一阈值下，栅格记忆把模拟迟报从 75/373 减到 37/373，误报却从每公里 22.6 次升到 70.1 次。
- [L10 最后十米目标引导](../research/active/l10-r0/CURRENT.md)已暂停。还没有证明系统能把人带到正确的入口。
- [DTR 当时的决定](../research/active/dtr-r0/CURRENT.md)：主线为盲杖互补前视感知，M3和A+LOCAL保留；原 5 格局部融合和 L2 仍作对照。[LOCAL v4](../research/active/dtr-r0/nearfield/CNH_SIM_DEFAULT_CANDIDATE.json)只用于模拟实验。

记录截至 2026-12-05。历史标记：`ALGORITHM_EXPLORATION / M3_RETAINED / HARDWARE_DEFERRED`。整理前原文见 Git `064d3435`（更早见 `243463f1`、`95f451e6`）。实验数据、失败记录和停止条件见各报告。
