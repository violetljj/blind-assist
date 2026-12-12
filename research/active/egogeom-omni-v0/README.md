# EgoGeom-Omni：实验与复现

[先看当前结论](CURRENT.md) · [项目进展](../../../docs/PROJECT_STATE.md) · [主 App 的融合演示](../../../docs/HARDWARE_OBSTACLE_DEMO.md)

我们想让眼镜提醒佩戴者注意盲杖不容易探到的障碍。相机估计距离，运动传感器帮助判断人是否正在靠近障碍。有 H3 测距传感器（ToF）时，还可以用它的回波修正距离。

## 为什么先试 G3.1 识别玻璃门？

测距模型可能看清门后的大厅，却没发现眼前的玻璃门，所以我们单独训练了一个识别玻璃的模块。比如商场餐厅的双开门（`t10k_0538`），旧版 G2 漏掉了整扇门，G3 和 G3.1 都标了出来。再看整组对比：

| 触发帧数 / 总帧数 | G2 | G3（`G3_omni`） | G3.1（`G31_bal_omni`） |
| --- | ---: | ---: | ---: |
| 前方有玻璃门时触发，Trans10K-v2 | 324/495 | 492/495 | 490/495 |
| 街景触发，`fresh_sanpo_real` | 0/270 | 14/270 | 3/270 |
| 街景触发，`sanpo_zs40` | 0/400 | 28/400 | 17/400 |

- **怎么算触发？** 离线脚本取画面中央 10 行 × 12 列的网格。至少 10% 的格子同时满足玻璃概率 ≥ 0.70、表面接近竖直（`|n_down| < 0.65`），就算触发一次。656 张含玻璃门的图片中，有 495 张的玻璃门标注覆盖了前方区域至少 10% 的格子，表中第一行只统计这 495 张。
- **为什么不选触发最多的 G3？** 与 G3 相比，G3.1 在玻璃门这组只少触发 2 次，在街景这组少触发 22 次。街边橱窗确实是玻璃，但不一定挡路；也有铁丝网被错认成玻璃。这两类情况需要分开看。
- **为什么暂不把 G2 换成 G3.1？** [同一组录像](RUNS.md#2026-12-13正对玻璃门和经过门边能分清吗)里，两版都找到了 3 段正面有框门。门开在侧边时，G3.1 更容易触发。下一步要看门是不是挡在行进路线里。
- **为什么还没替换 G2？** 这些公开图片已用于比较版本。Android 按佩戴角度划定前方范围，还要连续两帧确认。单张图片上的结果既不能当作实际提醒率，也不能拿来证明新版本在陌生场景中的表现。

| 要查什么 | 报告 | 脚本 |
| --- | --- | --- |
| G2 漏掉了哪些门？四套公开数据为什么只能算三组？ | [跨库复核与去重](cane_blind_band_probe/PUBLIC_GLASS_ZEROSHOT_AUDIT_20261205.md) | [评测 G2](cane_blind_band_probe/eval_g2_public_glass_zeroshot_colab.py) |
| 增加商铺和玻璃墙图片后，街景触发怎么变？ | [G3 训练及对照](cane_blind_band_probe/G3_MULTIDOMAIN_GLASS_RESULTS_20261205.md) | [训练 G3](cane_blind_band_probe/train_g3_multidomain_glass_colab.py) |
| 多看一些没有玻璃的街景有没有用？ | [G3.1 两种训练方案与错例](cane_blind_band_probe/G31_LOWFA_GLASS_RESULTS_20261205.md) | [训练 G3.1](cane_blind_band_probe/train_g31_lowfa_glass_colab.py) |

## 怎样复核提醒是否及时？

先看[中高障碍怎么划分](cane_blind_band_probe/RESULTS.md)，再看[低处障碍怎么算](cane_blind_band_probe/STEP1_ABLATION_RESULTS.md)。只评中高处时，如果前方只有低矮障碍，不提醒不算漏报，提醒也不算空路误报。

[三路融合实验（表 2.2）](cane_blind_band_probe/CAMERA_IMU_OPT_TOF_ARCHITECTURE.md)结合了空间位置、物体的逼近程度和陀螺仪校正后的画面运动。复核时用[同一份评分代码](cane_blind_band_probe/eval_cane_neutral_and_ablation.py)和[融合对照脚本](cane_blind_band_probe/eval_unified_camera_imu_fusion_local.py)，查 `opt_a_narrow_fusion_report.json` 中的 `benchmarks_38source`：

- 比较 `m6_ha70_nopg` 和 `fuse_m6par_ang08_gyro`。各设备共用阈值看 `shared_crossfit`，按设备分别选阈值看 `device_crossfit`。两种方式都按来源分两组交叉验证，不要和整批数据上选出的最优结果 `P5` 混用。
- `full_ground_centered` 统计所有高度，`midup_3zone_centered` 只看中高处。分母是模拟行人仍有时间反应的组合数，既不是独立路段数，也不是参与者人数。空路重复提醒数按模拟行走里程折算，和整段误报数分开算。
- 去掉视觉惯性里程计和 ToF（`cam_imu_novio_fuse`），各设备共用阈值。模拟行走 5.799 公里，空路上没有重复提醒，但 365 个组合中也只有 40 个得到及时提醒。

进一步排查：[遮住物体接地处会怎样](cane_blind_band_probe/OVERHANG_GLASS_COUNTERFACTUAL_RESULTS.md) · [不用绝对距离判断逼近](cane_blind_band_probe/SCALEFREE_TTC_AND_GLASS_HEAD_RESULTS.md) · [时序几何代码](egogeom_temporal_bev_v3.py) · [两帧尺度校正](causal_epipolar_scale.py)

## 为什么保留 v4.1？

- **测距稳定性。** [训练和回放日志第九阶段](OVERNIGHT_LOG_20261122.md)共记录 1,209 帧 H3 数据，包括机柜和走廊。单看亮走廊的 153 帧，区域平均距离的标准差从 v4 的 6.33 厘米降到 v4.1 的 0.82 厘米。这表示结果更稳定，不表示离真实距离只差 0.82 厘米。
- **比较 v4.2。** [Aria 的空路判断](math_theory/RESULTS_V5.md#第三轮实测)看最近五帧，检查模型是否在空路上给出了近距离障碍。用[同一规则复核 v4.2](eval_v42_full_audit.py)，结果见 `v42_full_forensic_audit.json` 的 `aria_clear_road_audit`。这是模型判断，不是手机已发出的提醒。
- **反例。** Oxford 的[边缘填色](math_theory/m14_conformal_s2_atlas_equivariance/sequence_transfer/RESULTS.md)降低了 9 段录像的测距误差，但[空路误报](math_theory/m14_conformal_s2_atlas_equivariance/alert_transfer/RESULTS.md)从 6/22 个时刻增加到 8/22。Aria 的[逐帧追踪](math_theory/m9_pgl4_frobenius_integrability/aria_alert_support/RESULTS.md)也说明，距离碰巧相近，不一定找对了障碍。

模型与训练：[v4.1 结构](egogeom_omni_v41_model.py) · [v4.1 训练](train_egogeom_omni_v41_l4.py) · [v4.2 训练](train_egogeom_omni_v42_l4.py) · [跨设备评测](eval_egogeom_v3_zeroshot.py) · [M1–M5 问题](CODEX_MATH_SPECS_V4.md)与[结果](math_theory/RESULTS.md) · [M6–M14 结果](math_theory/RESULTS_V5.md) · [Aria 运行记录](RUNS.md)

## 怎样打开手机上的调试页？

这不是首页的“融合演示”。调试页读取手机相机和运动传感器，选择“头戴”或“颈挂”只改变算法设置。即使加载支持 H3 的模型，这个页面也不输入 ToF 数据。

1. 在兼容 Hexagon v75 的手机上安装带本地 QAIRT 运行库的 `debug` 包。参考[构建配置](../../../app/build.gradle.kts)中的 `qairtRoot`、`enableDav2Snpe`；普通 APK 不会下载模型。
2. 把匹配的 QNN 模型放到应用外部文件目录下的 `egogeom-v41-g2/`。例如纯相机 G2 版的文件名是 `egogeom_omni_v41_pure_rgb_g2_v75_pc_fp16dec_a16.bin`。其他文件名见[模型列表](../../../core/vision/src/main/java/com/linnan/blindassist/vision/egogeom/EgoGeomRuntime.kt)。
3. 连接调试设备，执行 `adb shell am start -n com.linnan.blindassist/.debug.EgoGeomWearableDemoActivity`，按提示允许相机权限。检查[页面](../../../app/src/debug/java/com/linnan/blindassist/debug/EgoGeomWearableDemoActivity.kt)是否显示“v4.1 + G2 玻璃头”。如果显示“无玻璃头”，当前模型不会输出玻璃热图。

## 手机上的一次推理要多久？

S24 Ultra 上测的是混合精度版 `v4.1 pc_fp16dec_a16`。加速器计时和 APK 内计时的范围不同、输入也不同，不能相减来推算开销。两者都不包含从拍摄到提醒的全过程。

| 测试方式 | 输入 | 每次耗时 |
| --- | --- | ---: |
| G2 模型在加速器上运行，各 50 次取平均 | 纯相机 / 加入 H3 波形 | 14.48 / 17.14 毫秒 |
| G2 模型在 APK 内调用原生代码，各 15 次取中位数 | 同一张玻璃门图片，纯相机版 / 支持 H3 但关闭 ToF | 16.47 / 19.01 毫秒 |
| 不带 G2 的 v4.1 在 APK 内调用原生代码，15 次取中位数 | 固定机柜照片和 H3 记录 | 24.03 毫秒 |

**为什么不选更快的全 8 位版本？** 关闭 ToF 后，它和纯相机版的测距结果仍会相差一米多。用混合精度版加 G2，在 16 帧对照中关闭 ToF，两个版本的深度和玻璃概率输出完全一致。这里比的是模型之间的差异，不是相对真实距离的误差。

- 编译与测试：[混合精度选择](math_theory/m13_fisher_so_c_w8a8_silicon/SILICON_PERCHANNEL_PARETO.md) · [G2 编译和加速器测试](cane_blind_band_probe/compile_and_bench_v41_g2_s24u.py) · [温升](bench_s24u_thermal_soak.py) · [Atom 与 H3 回放](replay_atom_h3_e2e_s24u.py)。编译脚本读取的是 G2 权重，表中没有 G3.1 的实机数据。
- Android 实现：[Kotlin 几何与风险计算](../../../core/vision/src/main/java/com/linnan/blindassist/vision/egogeom/) · [QNN 运行库](../../../app/src/dav2Snpe/java/com/linnan/blindassist/vision/EgoGeomQnnRuntime.kt) · [JNI](../../../app/src/dav2Snpe/cpp/egogeom_qnn_jni.cpp) · [设备测试及所需样例](../../../app/src/dav2SnpeAndroidTest/java/com/linnan/blindassist/vision/EgoGeomQnnRuntimeDeviceTest.kt)

## 本地结果放在哪里？

以下路径都相对于 `artifacts.local/work/egogeom-omni-v0/`。这些文件不随 Git 下载，参见[本地产物说明](../../../docs/LOCAL_ARTIFACTS.md)。

| 子目录 | 关键文件 |
| --- | --- |
| 根目录 | `v41_history.json`、`cross_glasses_zeroshot_v41_final.json`、`real_h3_signed_replay_v41.json`、`s24u_v41_final_npu_report.json`、`v42_full_forensic_audit.json`、`bev_v3_fast_parallax_verification.json` |
| `cane_blind_band_probe/` | `opt_a_narrow_fusion_report.json`、`s24u_v41_g2_silicon_report.json`、`egogeom_v41_g2_android_device_report.json` |
| `cane_blind_band_probe/public_glass_zeroshot_v0/` | `public_glass_zeroshot_report.json` 和 G2 错例图 |
| `cane_blind_band_probe/g3_multidomain_v0/` | `g3_vs_g2_full_audit_report.json`、G3 权重和对比图 |
| `cane_blind_band_probe/g31_lowfa_v0/` | `g31_vs_g2_full_audit_report.json`、`v41_frozen_glass_head_g31_bal_omni.pt` 和对比图 |
| `s24u_thermal_soak/` | `thermal_soak_fp16_vs_pc_fp16dec_a16.json` |
| `atom_h3_e2e_s24u/` | `atom_h3_e2e_s24u_report.json` |
| `deploy_v41_pc_fp16dec_a16/` | 不带 G2 的模型与 `egogeom_android_device_report.json` |

新增一组相关实验时，像 `math_theory/`、`cane_blind_band_probe/` 一样单建主题目录，脚本和报告放在一起。整理前的两份入口文档见 Git `064d3435`。
