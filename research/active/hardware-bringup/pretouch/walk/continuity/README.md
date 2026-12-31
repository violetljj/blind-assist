# 预触 2 · 跨帧弱回波与无眼镜头位

[实验结论](RESULTS.md) · [背景校正](CALIBRATION.md) · [选择记录](FREEZE.md) · [限额](PLAN.md) · [上一轮](../filament/README.md)

无图形界面的离线引擎。运行脚本只用 Node 标准库。本轮在 Windows、PowerShell 7、Node v24.24.0 上完成，沿用本机合成开发记录和原主距离模型。没有连接设备、采集真人数据、训练新模型或触发实际提醒。

## 先看结果

从仓库根目录执行。小表只看本机摘要和来源标识，按动作、速度拆分时读相应计分块。全部数据与日志都在 artifacts.local 下。

~~~powershell
$c = 'research/active/hardware-bringup/pretouch/walk/continuity'
$old = Join-Path (Get-Location) 'artifacts.local/work/filament-20261230'
$out = Join-Path (Get-Location) 'artifacts.local/work/continuity-20270101'
node "$c/panel.mjs" $out
node "$c/panel.mjs" $out frames
node "$c/panel.mjs" $out heads
node "$c/panel.mjs" $out motion
node "$c/panel.mjs" $out speed
node "$c/panel.mjs" $out oracle
~~~

- 默认 combined 看原法、三帧、头位、组合。frames 只看细杆的帧数，heads 只看偏头的定位方式，motion 拆动作，speed 拆偏头细杆的速度（cm/s）。oracle 是事后真值诊断。算法看不到这些标签。
- n 是正负各自的趟数。quiet 只有负例。timely 及时，fp 负例任一次激活，lost 正例全程未报对，both 正例及时且负例安静，first 第一声即正确且及时，strict 第一段还要连续正确 0.2 秒。points 是截止前有直接点靠近目标的趟数，未要求通过补报门槛。mae_cm 是正例全拍横移平均绝对误差，off_at_cut 是截止误差超过 3 cm 的正例数。
- trim 为原距离快通道、空间占据辅助和原弱峰。three 在它之上加三帧。limited 是限制启动偏差修正的无标记轮廓。poor 增加低对比和遮挡，backup 再配头带。~ 左边给出头位，右边给出回波路径，没前缀时固定居中。

### 逐趟排查

~~~powershell
node "$c/example.mjs" $out 18 0 none trace
node "$c/example.mjs" $out 18 1 none trace
node "$c/example.mjs" $out 585 1 none trace
node "$c/example.mjs" $out 1792 0 limited trace
node "$c/example.mjs" $out 2690 0 limited trace
node "$c/example.mjs" $out 1792 0 limited export | node "$c/stream.mjs" $out
~~~

序号从零开始。0–1151 细暗杆、1152–1727 混合、1728–2303 偏头、2304–2687 额外干扰、2688–3263 偏头细暗。侧号 0 为碰撞，1 为贴边对照，单独干扰只有 0 且不会碰撞。trace 打印每段激活起点，全程安静时没有输出，是否指对目标还需裁判。export 输出不含场景标识或真值的 JSONL。末尾可以加 nominal 或 robust，默认为 nominal。

| 人为选取的配对序号 | 事后判分说明 |
|---:|---|
| 18 | 厚 3 cm、模拟反射系数 0.02、速度 0.84 m/s。固定居中，旧法和两帧版静默。三帧 1.667 s 开始报，2.560 s 触头，提前 0.893 s，负例安静。 |
| 205 | 亮背板前。一帧新增路径曾提前 0.850 s 报对，三帧没报对。各版第一声都先报了别处。 |
| 585 | 三帧在负例 2.167 s 发出新增误报，原法安静。 |
| 1792 | 向侧边探头。居中静默。limited 第一次报警时估计横移 −4.48 cm，提前 1.009 s 报对，负例安静。 |
| 2690 | 临近才偏，1 cm、0.02、1.36 m/s。组合在正例全程静默。 |

### 在线接口

[stream.mjs](stream.mjs) 的 session(model) 每次消费一条记录。第一条为 {"start":{"height":174,"head":"none"}}。身高单位 cm。head 还可选 outline、limited 或 external。视觉模式可在 start.zero 给最多 5 张静止启动图。start.background 取 nominal 或 robust。下一条 start 清空前一段状态。错误输入终止本段，命令行返回非零退出码。主距离模型用[原校验器](../filament/scores.mjs)读取与 $out 同级的 sweep-20261230/models/db.json。

- 之后每拍给 t，从零开始，按 60 Hz 前进。单位为秒、厘米、角度，坐标为右、上、前。只在有新帧时附加 tof 或 camera。不要重复交付同一帧。
- tof 含曝光末 t、pitch、roll、yaw、64 个轴深 depth。每帧 4 个槽，各 22 ms，10 Hz，帧末 66 ms 后才可交付。counts 与 ambient 一起给或一起省略。counts 为 576 个模拟等效计数，从零开始按行 1–3、列 1–6、斜距格 16–47 排列，格号变化最快。ambient 为每格等效背景。没有计数时保留普通距离判断。真实设备数据需要另做[解码、换算、位置与时序校验](../filament/BENCH.md)。
- camera 含曝光时间 t、arrival、orientation 和 pixels。姿态含 pitch、roll、yaw。像素为按行的 96×72 八位灰度。启动图只含姿态和像素。external 直接给该拍的 headCm，未给时回中。该接口供接入其他因果接收器，实验主选为 limited。
- 每拍输出 base、answer、added、available、ambient、pose 和 health。base 已经用了同一头位，added 只表示三帧通道补报。左右请求强度阈值 0.45。available 表示本拍有新计数窗，pose.ok 表示有近期观测，health 是距离输入状态。均不能解释为前方可通行。

## 复核已有计分

~~~powershell
node "$c/results.mjs" $out fresh selected rod one three
node "$c/results.mjs" $out fresh together edge trim limited~trim
node "$c/results.mjs" $out fresh together cross
node "$c/mount.mjs" $old $out report
node "$c/sanity.mjs" $out report
node "$c/bias.mjs" $old $out calibration report
node "$c/observer.mjs" $out report
node "$c/check-stream.mjs" $out nominal
node "$c/check-stream.mjs" $out robust
node "$c/audit.mjs" $out $old
node --test --test-concurrency=6 "$c/../../test.mjs" "$c/../*.test.mjs" "$c/../mounts/*.test.mjs" "$c/../triad/*.test.mjs" "$c/../occupancy/*.test.mjs" "$c/../sweep/*.test.mjs" "$c/../filament/*.test.mjs" "$c/*.test.mjs"
~~~

[results](results.mjs)核对代码、块摘要和配对顺序，重建各组或一次配对比较。给出两个策略时每个数组为新增、失去、差值区间下端与上端（百分点）。fp 或 lost 增加是退步。[audit](audit.mjs)还读取上轮 dropouts、三个上轮前向记录目录、本轮计分和相应的 source-study.json 摘要，验证相同路径的逐趟一致性，输出配对区间、能复盘的案例编号、截止前的计数差异以及计算记录。另五个专题报告分别用各自的 report 模式核对。

### 本轮实现核验

- 23 个批处理目录的代码与分块摘要核验通过。15 份常规汇总由计分块重新生成，与已留存摘要一致。其余滑移、移除障碍、观察者、两批背景处理的 5 份专题结果也已逐份重算比对。62,208 条重合策略记录核对一致，含旧双标记、头胸惯性、原始轮廓、选择前后与真值诊断共用的参照路径。这些是重复计分，不增加场景数。
- [check-stream](check-stream.mjs)每个块轮换抽一对。先导出无标注记录并逐行 JSON 往返，再用流式输出重新计分。默认模式 768 次回放、135,530 拍，稳健模式五种背景 1,560 次回放、276,870 拍。两条路径的首次、目标关联、强度过线段数、持续、提前量等所有已存紧凑评分字段一致。另检查已交付帧与已有提醒未被撤回。没有把它解读为所有中间浮点值逐位相同。
- 348 项测试通过。本机 Intel Core Ultra 7 251HX，默认模式略过前 8 块的计时。仅 ToF 输入 18,781 拍，处理耗时中位 / P95 为 70.6 / 178.8 μs。只有上视图 12,958 拍为 39.2 / 93.6 μs。两者同拍 2,675 拍为 116.2 / 267.2 μs。计时只含喂入已解析对象和决策，排除数据生成、传输、编解码和裁判。三帧响应数组 6,912 字节，未计其他缓冲和运行时。没有测微控制器性能。
- 主批处理累计约 382.7 秒作业墙钟、3,393.9 CPU 秒，按 23 份 run.json 相加，可能重叠。不含独立开发、归并、诊断核对与单测。新增前向 ToF 模拟共 19,785 趟，包括新批 6,144、提高子射线密度 2,304、共架 2,304 及零移核对 1、移除目标 1,728、连续背景 4,992、期望窗 2,304 及带噪声对齐核对 8。未用 GPU 或付费算力。本轮按[预算及停止条件](PLAN.md)结束。

## 从旧开发输入重建

这是再现说明，本轮已执行。以下会生成本地数据，使用同一工作根下未占用的新目录作 $dest，避免覆盖已有记录。旧依赖见[上一轮复现](../filament/README.md)，包括 main-all-far.arc.tile、main-all-near.arc.tile、main-wire-far.audit.tile 的 records 与 transport，以及 dropouts 和同级主模型。重建命令不会重新选择阈值。

~~~powershell
$dest = Join-Path (Split-Path $out) 'continuity-reproduction'
function Invoke-ContinuityStudy($source, $study) {
    node "$c/run.mjs" $old $dest $source $study 9
    node "$c/results.mjs" $dest $source $study | Set-Content -Encoding utf8 "$dest/$source-$study.json"
}
foreach ($study in 'contours','heads','frames','screen','geometry','posture','tips','selected') {
    Invoke-ContinuityStudy dev $study
}
node "$c/mount.mjs" $old $dest 9
node "$c/mount.mjs" $old $dest report | Set-Content -Encoding utf8 "$dest/rail.json"
node "$c/challenge.mjs" $dest fresh 9
foreach ($study in 'selected','together','recheck','diagnostic') {
    Invoke-ContinuityStudy fresh $study
}
node "$c/challenge.mjs" $dest dense 9
foreach ($source in 'dense','dim','wire') { Invoke-ContinuityStudy $source selected }
node "$c/sanity.mjs" $dest 8
node "$c/sanity.mjs" $dest report | Set-Content -Encoding utf8 "$dest/sanity.json"
node "$c/calibrate.mjs" $dest 9
foreach ($source in 'dev','calibration') {
    node "$c/bias.mjs" $old $dest $source 9
    node "$c/bias.mjs" $old $dest $source report | Set-Content -Encoding utf8 "$dest/$source-bias.json"
}
node "$c/observer.mjs" $dest 9
node "$c/observer.mjs" $dest report | Set-Content -Encoding utf8 "$dest/observer.json"
node "$c/audit.mjs" $dest $old
~~~

中断的同版块任务可把 --resume 放到命令最后，校验计划一致后才复用。完整证据位于 artifacts.local/work/continuity-20270101/，保留每对结果、输入、失败条件、版本摘要、运行时间与单测日志。前期的五条独立探索见[沿轨迹累积](TRACKS.md)、[水平合并](POOLING.md)、[双耳夹](AURICLE.md)、[双六轴](INERTIAL.md)和[无标记轮廓](SILHOUETTE.md)。
