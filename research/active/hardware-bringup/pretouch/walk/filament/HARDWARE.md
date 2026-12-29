# 一颗 8×8 ToF 能取到什么

2026-12-30 · [试验范围](PLAN.md) · 选型与台架建议。这里核对厂商接口和传输预算，没有接触设备，也没有用某一颗芯片标定仿真器。

**本项目已有 VL53L8CH。** 先看[现有 H3 配置、纸靶和总线瓶颈](BENCH.md)。下面的型号比较供没有现成器件时参考。

**已有 VL53L5CX / L8CX 就先用常规距离做基准。** 要验证低于固件选峰门槛的弱信号，优先考虑能输出紧凑归一化直方图（CNH）的 VL53L8CH。ST 的 [SATEL-VL53L8](https://www.st.com/en/evaluation-tools/satel-vl53l8.html) 套装含两块板，标明支持 CX 和 CH 两种评估。实验只需一块，分别测试两种驱动。不要假设任意零售 CX 模块可改用 CH 功能。

## 先看量程条件

连续 8×8、15 Hz、满视场 17% 灰卡，内区典型最大量程如下。厂商按有效距离的检出比例测最大量程，两份表的测试条件与光学系统各有差异。

| 型号 | 暗室 | 5 klx | 厂商测试 |
|---|---:|---:|---|
| VL53L5CX | 1.30 m | 0.80 m | [DS13754 §7.2，表 20](https://www.st.com/resource/en/datasheet/vl53l5cx.pdf#page=22)，脚注称灰卡在 940 nm 实测 13% |
| VL53L8CX | 2.45 m | 1.15 m | [DS14161 §8.2，表 19](https://www.st.com/resource/en/datasheet/vl53l8cx.pdf#page=25) |

这里的灰卡填满全部分区。按[仿真几何](../sweep/OPTICAL.md)，横跨一格、厚 1 cm、正对且距离 1.5 m 的杆，只占约 6.4% 的格高（1 cm ÷ 15.5 cm）。位置跨格时回波还会分散。不能把满场灰卡距离直接套给细杆，也不要由肉眼看起来黑推断 940 nm 反射率。

## 普通 CX 能做的三组对照

1. **时序**。先设 8×8，再设帧率。两款在 8×8 下均为 1–15 Hz。自主模式的积分时间可调，默认 5 ms，四次积分总和另加开销必须短于一帧，否则周期会变长。先对比 15 Hz 下每次 5、12、15 ms，再试 10 Hz 下每次 22 ms。连续模式另测 15 Hz，积分时间设置在此模式无效。记录实际交付周期和首帧时间。模拟使用每段间隔 1 ms 的排程，实际分区顺序和开销仍需校时。[UM2884 §4.3–4.6](https://www.st.com/resource/en/user_manual/um2884-a-guide-to-using-the-vl53l5cx-multizone-timeofflight-ranging-sensor-with-a-wide-field-of-view-ultra-lite-driver-uld-stmicroelectronics.pdf#page=8) · [UM3109 §4.3–4.6](https://www.st.com/resource/en/user_manual/um3109-a-guide-to-using-the-vl53l8cx-ultralite-driver-uld-stmicroelectronics.pdf#page=9)
2. **近峰和最强峰**。每区默认只报最强目标。编译时可将 `platform.h` 的 `VL53L5CX_NB_TARGET_PER_ZONE` 或 `VL53L8CX_NB_TARGET_PER_ZONE` 设为 2（范围 1–4），对同一批有效目标比较最强与最近。手册给出双目标最小间距 600 mm，满足间距也不保证细杆成峰。先固定锐化设置，再单独比较邻区干扰。两版手册中的默认值分别为 14% 与 1%。[UM2884 Rev 7 §4.8–4.10](https://www.st.com/resource/en/user_manual/um2884-a-guide-to-using-the-vl53l5cx-multizone-timeofflight-ranging-sensor-with-a-wide-field-of-view-ultra-lite-driver-uld-stmicroelectronics.pdf#page=10) · [UM3109 Rev 12 §4.8–4.10](https://www.st.com/resource/en/user_manual/um3109-a-guide-to-using-the-vl53l8cx-ultralite-driver-uld-stmicroelectronics.pdf#page=11)
3. **有效性**。保存每区目标数、环境光率、启用的 SPAD 数，各目标距离、状态、信号率（kcps/SPAD）、距离标准差估计及反射率。主对照只用目标数大于零且状态为 5 的距离。6、9 单列看新增与误报，1、8 仅作弱信号诊断。信号率需单独映射到仿真净计数。先用正对平板和单侧标志物查清分区翻转及轴深，避免给已经投影的结果再乘一次余弦。[UM2884 §2.2、§5](https://www.st.com/resource/en/user_manual/um2884-a-guide-to-using-the-vl53l5cx-multizone-timeofflight-ranging-sensor-with-a-wide-field-of-view-ultra-lite-driver-uld-stmicroelectronics.pdf#page=13) · [UM3109 §5](https://www.st.com/resource/en/user_manual/um3109-a-guide-to-using-the-vl53l8cx-ultralite-driver-uld-stmicroelectronics.pdf#page=16) · [ST 工程师对 L5CX 轴深的说明](https://community.st.com/mems-sensors-48/for-vl53l5cx-what-does-resultsdata-distance-mm-zonenum-exactly-mean-7106)

标准 ULD 的 `detection thresholds` 对测距结果设中断条件，`USE_RAW_FORMAT` 改变返回值格式。两者都没有公开让主机降低内部选峰门槛或读取原生直方图的接口。参见上述手册 §4.12、§5.4 及 [ST TN1527 第 2 页](https://www.st.com/resource/en/technical_note/tn1527-frequently-asked-questions-on-compact-and-normalized-histograms-cnh--stmicroelectronics.pdf#page=2)。

## 直方图路线要过两道关

**读得出。** L8CH 的 CNH 已经扣除环境背景并归一化，同时返回同尺度背景值。不能把仿真里已知的背景期望、绝对计数或原生 120 格全部照搬。可指定区域、合并分区、设共同起始格、格数和合并倍数。原始格宽 250 ps，约合径向 37.5 mm。换窗口时可能损坏一帧，优先固定窗口。[UM3183 §5](https://www.st.com/resource/en/user_manual/um3183-a-guide-for-using-the-artificial-intelligence-enabler-vl53l7ch-and-vl53l8ch-multizone-timeofflight-tof-sensors-stmicroelectronics.pdf#page=15) · [TN1527 第 2 页](https://www.st.com/resource/en/technical_note/tn1527-frequently-asked-questions-on-compact-and-normalized-histograms-cnh--stmicroelectronics.pdf#page=2)

**传得完。** 按 UM3183 §5.6–5.8，字节数为 `28 + 5 × 输出区数 × (格数 + 1)`，各块按四字节对齐，总计不超过 6,160 B。下表均已对齐。厂商 64 区 × 18 格例子，在 1 MHz I²C 上约 56 ms，未传逐区目标结果。下列时间只算 CNH 载荷，I²C 每字节含确认位共 9 个时钟，SPI 每字节 8 个时钟。地址、目标结果、处理和排队另计。[DS14310 表 18–20](https://www.st.com/resource/en/datasheet/vl53l8ch.pdf#page=23) · [UM3183 §2.3](https://www.st.com/resource/en/user_manual/um3183-a-guide-for-using-the-artificial-intelligence-enabler-vl53l7ch-and-vl53l8ch-multizone-timeofflight-tof-sensors-stmicroelectronics.pdf#page=4)

| CNH 方案 | 字节 | I²C 1 MHz 下限 | SPI 3 MHz 下限 |
|---|---:|---:|---:|
| 全 64 区 × 120 格 | 38,748，超限 | — | — |
| 全 64 区 × 18 格 | 6,108 | 55.0 ms | 16.3 ms |
| 8 列 × 3 行 × 46 格 | 5,668 | 51.0 ms | 15.1 ms |

[受限对照](weak.mjs)取模拟图像从 0 起的第 1–3 行，原始格 `[15,61)`，仿真径向约 56–229 cm。两侧各留 4 格给峰值积分，能新提取的候选峰中心范围更窄。实物需标定格零点和翻转。若还取主深度、目标数和状态，须按实际驱动回包计时。**这组数据用 I²C 无法实现帧末后 33 ms 完整交付。** SPI 有时间余量，能否达成还需测量。

另一款 [TMF8828，DS000693](https://look.ams-osram.com/m/52236c476132a095/original/TMF882X-DS000693.pdf#page=4) 的 8×8 由四个 4×4 分时构成。常规测距在 125k 次迭代下最高 15 Hz。原生直方图采用阻塞读取，每帧 8 × 30 包，每包 135 B，按 1 MHz I²C 仅数据传输至少 291.6 ms。适合离线研究，无法原样复用本轮 15 Hz 整帧时序。[AN001015 §4.11](https://look.ams-osram.com/m/5bfe4f6d8a09e607/original/TMF882X-Host-Driver-Communication-AN001015.pdf#page=45)

## 头部相对位置的额外开销

- **双惯性**。胸前已有六轴时额外加一颗。以 [LSM6DSO](https://www.st.com/resource/en/datasheet/lsm6dso.pdf#page=17) 为例，两个 7 位 I²C 地址为 0x6A / 0x6B。可从 [104 Hz 双通道采样](https://www.st.com/resource/en/datasheet/lsm6dso.pdf#page=44) 起步，记录各自时戳并配准时钟。仿真按 100 Hz，接实物需按实际时间积分或重采样。倾角相同仍可有横移，动态头肩姿势要另测。
- **被动标记**。头上只需两个可辨识标记，胸前增加一个向上的小相机。单色 [Himax HM01B0](https://www.himax.com.tw/zh/products/cmos-image-sensor/always-on-vision-sensors/hm01b0/) 支持 320×240 窗口。按 8 位灰度、15 Hz，处理器每秒接收约 1.15 MB，宜现场提取两个中心和时间戳。按水平 84° 针孔估算，直径 9 mm 的标记正对镜头、距离 20–35 cm 时只占约 8–4.6 像素。具体镜头的近焦、视角、曝光、遮挡与时延都需验证。

以上比较新增器件与接口负担。没有主张实际采购价格、佩戴效果或通行安全。
