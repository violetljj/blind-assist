# 一颗 8×8 提前看细杆，用低成本信号估计头偏

后续已在[三帧和无标记轮廓](../continuity/RESULTS.md)中比较累积收益、免眼镜方案和偏头细暗组合。沿用本页的 66 ms 小窗口条件。

[离线故障回放](VIRTUAL.md) · 镜框滑移、遮挡、单点续跟与细暗杆失时分解，含沿用既有记录的命令。

[结论与失败条件](RESULTS.md) · [头部位置](HEAD.md) · [台架与传输](BENCH.md) · [JPEG 标定](FIT-LENS.md) · [合并距离格](GROUPED.md) · [插值取舍](BRIDGES.md) · [计划](PLAN.md) · [换种子前的选择](FREEZE.md)

这是 [walk](../README.md) 的无界面研究模块。固定一颗胸前 ToF 和同挂点六轴。主距离路径沿用 [liveD](../sweep/README.md)，弱回波只能在主路径安静时补报。位置分支只给头中心相对胸前中线的横移。未知动作与真实位置在合成器和独立裁判一侧。实验不控制硬件、不连接网络、不训练新模型，也未接入实际报警设备。

## 用本机已有记录

从仓库根目录用 PowerShell 7。Node v24.24.0，只依赖标准库。路径指向已跑完的开发批和同级的 `sweep-20261230/models/db.json`。机器可读结果写到标准输出。避免指定同名产物覆盖已有证据。

~~~powershell
$f = 'research/active/hardware-bringup/pretouch/walk/filament'
$root = Join-Path (Get-Location) 'artifacts.local/work/filament-20261230'
node "$f/quick.mjs" $root
node "$f/quick.mjs" $root --json
node "$f/example.mjs" $root 77 0 trace
node "$f/example.mjs" $root 77 1 trace
node "$f/example.mjs" $root 2304 0 trace room
node "$f/example.mjs" $root 77 0 export | node "$f/instrument.mjs" $root
~~~

[quick](quick.mjs)从原计分块归并主要读出设置、细杆、圆线、偏头和负例，核对 33 ms 主方案与独立逐帧复算的计数及正确时间。无需读取整份原始光子流，本机一次耗时约 1.4 秒。n 为正负各自的趟数。timely 为及时，fp 为负例任一次报警，lost 为正例全程未报对，first 为第一声即正确且及时，held 为有一段正确持续 ≥0.2 秒且起点及时，strictFirst 要求第一段本身合格，both 要求正例及时且负例安静。完整证据核对另见下文。

[example](example.mjs)用从零开始的**配对序号**和侧号，0 为碰撞，1 为负例。完整场景编号为配对序号乘 2 加侧号。最后的 room、mixed 或 backlit 会启用相机和丢点衰减，省略则固定居中。trace 只列首次请求，不假定它指对了目标。下列结论还用离线计分核实过。都用 +10°、10 Hz、22 ms、trim、66 ms，刻意挑出正反例，不能据此估计成功率。

| 序号 | 看什么 |
|---|---|
| 77 | 厚 2 cm、反射系数 0.12、速度 1.17 m/s。接触前 0.402 秒变成 0.902 秒，负例两法均安静。 |
| 159 | 亮背板前。正例两法都及时，负例从安静变成 2.567 秒首次激活。 |
| 32 | 1 cm、反射系数 0.02、高背景。两法对碰撞全程静默。 |
| 2304 | 早偏向。居中静默，启用 room 时估计头偏左 6.52 cm，首次正确请求提前 1.291 秒，负例仍安静。 |

## 逐帧喂自己的算法

[纯输入适配器](instrument.mjs)提供 `session(model)` 和常驻 JSONL，每个输入对象一行，先 start 再按 60 Hz 给时钟。单条报错会清除状态，继续前重新 start。示例命令中的 export 是完整带数据的接口样本，不含标签、速度真值或未来姿态。

- start 含身高 height（cm）、交付延迟 delay（ms，缺省 66）、layout（trim、wide、mini、low 或仅普通距离 range）、head（none、external 或 spots）。可选 dropout（instant、fade、hold），默认 instant。相机初始标定为 zero 数组。当前适配器针对 10 Hz、每段 22 ms、胸前 +10° 的标定，其他时序需单独配置底层接收器。
- 时钟 t 以秒计，从零开始，严格递增。无观测也送时钟。送达时附 tof，含其自身帧末 t、已标定的 pitch / yaw / roll（度）与 64 个行优先轴深 depth（cm，零为无返回）。不得提前、重复或补发过期帧。相邻测量的前进速度只由原主通道估计。
- 额外的 counts（trim 共 576 个，逐行、逐列、逐距离格）和 ambient 必须同时出现。为**校准后的非负等效计数与单格等效背景**，不是原始 ULD 数据。两项都省略时该帧无新增弱峰，普通距离仍处理。其他尺寸与硬件限制见[台架](BENCH.md)和[归一化限制](CNH.md)。
- external 接每拍 headCm，正数向右，缺测时省略。spots 接 camera 包，含曝光 t、到达 arrival、orientation 及 spots。角度使用同一挂点坐标，质心在经标定的 320×240 坐标。不能把未经校正的 VGA 质心直接塞进来。输出 pose.observed 表示尚未过期，pose.retained 标识已过期而暂留。**从纸靶 JPEG 得到的 cm 只适用于静止标定架。**
- 输出 base 和 answer 含左右强度、支撑点和采集时刻。added 为是否由补报提供，available 为本拍有无有效回波窗，health 是主流状态。gap、empty、无额外窗和静默都不能视为已判定安全。传输、图像解码、佩戴反馈和人的反应不在算时内。

[独立流式核验](instrument-check.mjs)把导出的对象序列化再还原。672 趟、125,892 拍，比较两条通道的首次激活时刻、累计时长、段数，含 48 趟有相机输入。Intel Core Ultra 7 251HX，剔除首 32 趟预热，到达 ToF 且无相机的 18,578 拍，中位 37.1 µs、P95 122.4 µs、P99 235.2 µs。这里是本机 Node 消费一次已校准输入的时间，不代表 MCU、串口或相机速度。

## 核验、静止台架与复跑

~~~powershell
node --test "$f/*.test.mjs"
python -B "$f/fit-lens-test.py" -v
node "$f/verify.mjs" $root
node "$f/onset.mjs" $root
node "$f/visibility.mjs" $root main-all-far.arc.tile
node "$f/visibility.mjs" $root main-wire-far.audit.tile
node "$f/review.mjs" $root summary all-far.arc.tile/port
node "$f/review.mjs" $root paired
node "$f/transport.mjs" $root main-all-far.arc.tile report
node "$f/dropouts.mjs" $root report
node "$f/instrument-check.mjs" $root
node "$f/board.mjs"
node "$f/lens.mjs"
~~~

静止灰度 JPEG 台架用本机 Python 的 NumPy 和 Pillow。另可用安装了 ReportLab 的 Python 生成带转轴的纸靶。下列以新文件名为例。Windows 默认用微软雅黑，其他地方可在文件名后给常规与粗体中文字库路径。用 [FIT-LENS](FIT-LENS.md) 的命令处理本地合成样张。

~~~powershell
codex-python "$f/target.py" "$root/output/pdf/marker-copy.pdf"
python -B "$f/fit-lens-bench.py" check
python -B "$f/fit-lens-drift.py"
~~~

[主批作业单](trial.mjs)可在**单独空目录**复建，不要给它指向其他实验数据。已有同级旧模型时直接使用并核对指纹。若只拿到 Git 源码且没有模型，可用[上轮重建脚本](../sweep/rebuild.mjs)的 models 模式从其锁定训练场景复建。下面是另一次独立复跑的步骤，不属于本轮实际用量，亦不会在读取结果时自动执行。

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$new = Join-Path (Get-Location) 'artifacts.local/work/reproduce-filament'
$root = Join-Path $new 'filament-20261230'
$old = Join-Path $new 'sweep-20261230'
if (Test-Path -LiteralPath $new) { throw 'Choose a new path' }
New-Item -ItemType Directory -Path $root, $old | Out-Null
$env:TEMP = $root
$env:TMP = $root
node "$f/../sweep/rebuild.mjs" $old models 6
node "$f/trial.mjs" $root 10
node "$f/verify.mjs" $root
node "$f/review.mjs" $root summary | Set-Content "$root/summary-checked.json" -Encoding utf8NoBOM
node "$f/review.mjs" $root paired | Set-Content "$root/paired.json" -Encoding utf8NoBOM
$ids = 'main-all-far.arc.tile','main-all-near.arc.tile','main-wire-far.audit.tile'
foreach ($id in $ids) { node "$f/transport.mjs" $root $id 9 }
node "$f/dropouts.mjs" $root 9
foreach ($id in $ids) {
    foreach ($job in 'coarse-review','grouped-review','measured-review') {
        node "$f/$job.mjs" $root $id 9
        node "$f/$job.mjs" $root $id report | Set-Content "$root/$job-$id.json" -Encoding utf8NoBOM
    }
}
foreach ($id in $ids[0..1]) { node "$f/crown-check.mjs" $root $id }
node "$f/quick.mjs" $root
~~~

主批完整时会先核对内容与源码再跳过。中断的单个采集、计分或传输作业在命令尾加 `--resume`，仅能接续输入、源码、平台、工作计划都相同的作业。主批本身还可分 capture 和 score 两段。历史探索的安装角搜索、折转和人工选型不在复建命令里。各方向的开发记录见[弱峰](WEAK.md)、[旧细杆重放](THIN.md)、[双六轴](NECK.md)、[质心](MARKER.md)和[像素](PIXELS.md)。

## 本次证据

- 先写 [PLAN](PLAN.md)，开发 55 份光学记录 45,696 趟，另计折转 5,376 趟。84 个计分作业共 78,624 趟重放。再以 `18d5fbf3` [冻结](FREEZE.md)主批。主批 29 份光学记录 104,448 趟，71 个计分作业、303,552 趟重放、2,995,584 条策略计分。**合计 155,520 / 156,000 趟前向仿真预算**。不同配置复用相同几何，不是 155,520 个独立场景。之后的读出压缩、插值和时延研究只重放记录。原先的 80,000 趟、静止板、头位单项与测试另列。
- 10 工作线程，主批采集和计分的分项 wallMs 合计 753.74 s，不含启动、外部报告、全部开发与核验。没有 GPU 训练。旧模型内容指纹为 `66bedf40fe790087f0e411c1b17ac64a24ab639f4d7561f2f809c864ea1c029a`。主批主传感器记录指纹为 `5bdf7f10778fe882a191956ae5fd652e2d0810f24b0b4839364c63caa95b775f`。
- [verify](verify.mjs)逐块查验，复建主批配对与采集条件，核对 13,350 个主批块和 4,164 个开发块，重放主批抽样 142 趟。另有 22,053 次逐拍对照和 1,386,432 次补报不压制主判断的分项检查。完整复核、第一声严格复核和掉点压力汇总各独立重算一次，输出与存档一致。上轮验证器也重跑通过。
- 主目录下 `audit.json`、`summary-checked.json`、`paired.json`、`onset.json`、`sight-*.json`、`portable.json` 分别是主审计、汇总、成对差值、第一段、可见性和逐帧耗时。旧 `summary.json` 仅作来历留存。新汇总把原 firstHeld 改称 firstAndAnyHold，严格首段另由逐拍程序给出。原始计分块对中点和三档量化未单存有效掩码，汇总时已采用同一双标接收器的有效时钟。已比对其余所有汇总数字不变。
- `bus-*.json`、`coarse-*.json`、`grouped-*.json`、`measured-*.json`、`crown-*.json` 分别是传输、原粗格量级、不同合并倍数、插值与头顶等待。另有 `dropouts.json`、`reverse.json`、`boards.json`、`slide.json` 和 `fit-lens/`。配套结果都留在 artifacts.local，源码和判断依据进仓库。没有真机数据、受保护评测或正式替换。
