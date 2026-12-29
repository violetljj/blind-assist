# 一颗 VL53L8CH 的受限直方图，哪些能从仿真搬到实物

[单颗 8×8 试验](PLAN.md) · [器件约束](HARDWARE.md) · [本次输入窗口](crop.mjs) · [压力函数](cnh.mjs) · [已有记录复算](cnh-check.mjs)

**24 区 × 48 个距离格能放进规定的数据块。当前缺的是把实物数值换成模拟计数的标定。** 最近这批开发数据上，加大增益、背景和数值舍入误差后，仍能在同一帧、同一区、轴深相差不超过 6 cm 的范围找回 93.0% 的原有额外候选。这个百分比衡量读出重复性。它没有判断这些候选是真的杆还是噪声，也不能预测真机检出率。

## 从硬件到程序，还差哪几步

1. **开窗。** [crop.mjs](crop.mjs) 取从左上数的列 1–6、行 1–4，均从零起算。每区独立输出一行直方图。若将它映射到紧凑归一化直方图（CNH），先校正相机左右和上下方向，再在 64 区映射表中给所选区连续编号 0–23，其余填 −1。所有选区共用 `start_bin = 6`、`num_bins = 48`、`sub_sample = 1`。每帧 `28 + 24 × (48 + 1) × 5 = 5,908` 字节，低于 CNH 上限 6,160 字节。主距离、目标状态和总线协议开销另算。1 MHz I²C 仅此数据按 9 位/字节至少要 53.2 ms。[ST UM3183 §5.3–5.8](https://www.st.com/resource/en/user_manual/um3183-a-guide-for-using-the-artificial-intelligence-enabler-vl53l7ch-and-vl53l8ch-multizone-timeofflight-tof-sensors-stmicroelectronics.pdf#page=15) · [ST DS14310 表 18–20 和图像方向](https://www.st.com/resource/en/datasheet/vl53l8ch.pdf#page=23)
2. **确定距离轴。** 实物测距核每格 250 ps，标称斜距跨度 37.5 mm，共 128 格。模拟器是 120 格，每格约 37.47 mm。所取的 [6,54) 窗口在两者有效索引的交集内。按标称格距，格边界约 22.5–202.5 cm。保留质心两端各四格后，[stripe](stripe.mjs) 可选择的峰中心约 39.4–185.6 cm。起始格相对零距离回波中心编号。实物仍需按区核对测距偏移和从斜距到轴深的变换，防止对已是轴深的普通测距再乘一次余弦。[ST DS14310 第 23 页](https://www.st.com/resource/en/datasheet/vl53l8ch.pdf#page=23) · [ST 培训资料第 24–26 页](https://community.st.com/ysqtg83639/attachments/ysqtg83639/imaging-sensors-forum/4325/2/VL53LxCH_Training_Part_2_External%202.pdf#page=24)
3. **保留符号。** 每个格值和每区背景量均有一个有符号 32 位整数和一个 8 位比例因子，解码为 `value = integer / 2 ** scaler`。ULD 数据块把整数与比例因子分别存放，按区号再按距离格排列，块起始位置四字节对齐。可用 `vl53lmz_cnh_get_block_addresses()` 取地址。收到的是已经归一化、已扣背景并做过盖板串扰处理的值，允许出现负数。先截掉负数会在纯背景上制造正偏置。[ST UM3183 §5.7–5.8](https://www.st.com/resource/en/user_manual/um3183-a-guide-for-using-the-artificial-intelligence-enabler-vl53l7ch-and-vl53l8ch-multizone-timeofflight-tof-sensors-stmicroelectronics.pdf#page=17) · [ST TN1527 第 2–3 页](https://www.st.com/resource/en/technical_note/tn1527-frequently-asked-questions-on-compact-and-normalized-histograms-cnh--stmicroelectronics.pdf#page=2)
4. **寻找信号尺度。** 每个区另有与直方图同步、同尺度的 CNH 背景值。普通测距还可输出有效 SPAD 数量、目标数、状态、距离、信号率和环境光率等，后两者用 kcps/SPAD。普通环境光率不能直接充当 CNH 背景。TN1527 用收到光子的返回率描述信号来源，培训资料又指出绝对数值随积分时间变化。两者都没有给出可直接恢复未处理光子计数的系数。仿真的 `raw.ambient` 则是单格背景计数期望值，`raw.tile` 含背景。[ST UM3183 §5.5、§6.1](https://www.st.com/resource/en/user_manual/um3183-a-guide-for-using-the-artificial-intelligence-enabler-vl53l7ch-and-vl53l8ch-multizone-timeofflight-tof-sensors-stmicroelectronics.pdf#page=16) · [ST TN1527](https://www.st.com/resource/en/technical_note/tn1527-frequently-asked-questions-on-compact-and-normalized-histograms-cnh--stmicroelectronics.pdf#page=2) · [ST 培训资料第 24 页](https://community.st.com/ysqtg83639/attachments/ysqtg83639/imaging-sensors-forum/4325/2/VL53LxCH_Training_Part_2_External%202.pdf#page=24)

本次 6 列 × 4 行窗口和[早期 8 列 × 3 行窗口](WEAK.md)是同一组模拟计数的两个独立对照。没有假设实物能在同帧把两份载荷都发回来。

## 两个不依赖场景的压力条件

[代码](cnh.mjs) 的 `stress(raw,{kind,seed})` 仅读取 `tile`、`ambient`、`depth`、`t`。主轴深度与帧末时刻原样保留。额外证据从扰动后的 tile 重新提取。同一配对条件的正负例使用相同种子。没有重新照射、二次抽取光子或读取真实距离、移动轨迹。

| 条件 | 归一化后剩余增益误差上界 | 背景估计偏差上界 | 下游舍入步长 |
|---|---:|---:|---:|
| mild | 10% | 0.08 √b | 1/32 |
| harsh | 40% | 0.32 √b | 1/4 |

这是人为选择的敏感性包络。三项同时变化，只能看组合影响。量化步长采用模拟计数单位，表示后处理舍入，不能解读成 ST 数据格式的最低有效位或厂商误差保证。

- 对原始模拟计数 n 和背景期望 b，每区先产生固定增益 g，其中七成由全程共同扰动决定，三成由区内固定扰动决定。背景估计 B 在 b 上加入区内固定误差和逐帧误差各半，负值归零。扰动项由种子、区号和帧末微秒时刻决定，两种压力同方向、不同幅度。
- 对 `g × (n − B)` 和 `g × B` 分别舍入，模拟送入算法的带符号残差和独立背景量。因为 [stripe](stripe.mjs) 目前只收一个背景值，取 24 区背景的中位数作为共同基线。每格恢复为 `max(0, 舍入后残差 + 共同基线)`。这一步保留了背景扣除后的负波动，对强烈空间不均匀照明仍有局限。
- 另提供 `toStripe({net,levels,depth,t},countsPerUnit)`。传入已解码、按模拟分区顺序重排的 1,152 个有符号净格值、24 个同尺度背景量，以及 64 个校准过的主轴深度（cm）和帧末秒数。若实物每单位可等效为 k 个模拟计数，第二参数就传 k。默认 1 只用来回放压力试验。传入真实数据前，需单独建立该标定。

**台架上如何检查尺度。** 固定积分时间和读出模式，在静态背景、几个光照水平下分区记录 CNH 背景和无回波格的时间序列。在噪声近似独立泊松且乘性增益为常数的简化条件下，原始方差与均值近似相等，因此可用解码背景均值除以无回波净格的时间方差，初估每单位等效计数。再检查各区的这个比值、相邻格协方差和真实平板的峰位是否稳定。若扣背景、串扰残余或动态积分使方差随区和时间明显变化，应直接按实测噪声重建阈值。这个标定想法还没经过实物验证。

## 在已有 40,197 帧上复查

[只读复算](cnh-check.mjs) 使用 `pilot-all-far.tall.tile`，10 Hz，胸前 +14°，每槽 22 ms，模拟信号倍率 0.1171。1,344 趟，每趟用 `unit.seed ^ 0x36ac12fd`。每次只统计 `stripe(...)(raw).local` 输出的**额外候选格**，一帧一个区至多一个。变化仅按同一帧同一区比对。这里的 6 cm 比较两份候选轴深，没有使用场景实体判分。

| 分组 | 条件 | 原候选 | 扰动后候选 | 原格消失 | 新格出现 | 保留同格且轴深变化 ≤6 cm |
|---|---|---:|---:|---:|---:|---:|
| 全部 | mild | 10684 | 10658 | 162 | 136 | 10518 |
| 全部 | harsh | 10684 | 10552 | 740 | 608 | 9936 |
| 杆组 576 趟 | mild | 4540 | 4526 | 76 | 62 | 4462 |
| 杆组 576 趟 | harsh | 4540 | 4461 | 302 | 223 | 4235 |

harsh 下原有 740 个候选格消失，新出现 608 个，总数只少了 132 个。在原先有候选的 1,019 趟中有 17 趟变为全程没有，另有 12 趟从无到有。由此无法判断被筛掉的是误报还是真实障碍。整趟及时提醒、误报和无关联需再跑带裁判的主流程。

~~~powershell
$f = 'research/active/hardware-bringup/pretouch/walk/filament'
$base = Join-Path (Get-Location) 'artifacts.local/work/filament-20261230'
node --test --test-concurrency=1 "$f/cnh.test.mjs"
node "$f/cnh-check.mjs" $base
~~~

本机输出 `cnh/pilot.json`，所读记录摘要 `ae3720b0cc51f31d2d10ce5228522a69a3f06c49497c1d5fb130b721af7ff571`。只回放已有开发记录，不占用新增光学仿真预算。
