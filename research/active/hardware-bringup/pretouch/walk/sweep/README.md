# 单颗 8×8 的快速判定与占据辅助

[看结论](RESULTS.md) · [第二轮方案](ROUND2.md) · [第一轮复核](ROUND1-RESULTS.md) · [开发迭代](ITERATIONS.md) · [同一观测的相反结果](POSITION.md) · [擦肩对照](SHOULDERS.md) · [平板偏摆](FIXTURE.md) · [计算和证据](RECEIPTS.md)

用一颗测距器和同挂点六轴做上半身碰撞预警的无界面实验。可单条输入、常驻 JSONL、共用物理流批量对比、查任一反例、脱离仿真器逐帧运行。Node 标准库，验证环境 v24.24.0。以下从仓库根用 PowerShell 7 执行。无需打开设备或连接网络。

~~~powershell
$s = 'research/active/hardware-bringup/pretouch/walk/sweep'
$root = Join-Path (Get-Location) 'artifacts.local/work/sweep-20261230'
'{"spec":{"scene":0}}' | node "$s/probe.mjs"
~~~

## 快速查一条路

[probe.mjs](probe.mjs) 一行一问、一行一答。上一条出错会返回 `ok:false`，下一条仍可用。省去目录只跑纯点 p1 和不需训练的 R。有本地模型时在末尾加 `$root`。例如下面四行可在同一个进程依次运行。

~~~powershell
@'
{"spec":{"scene":0,"cfg":{"height":175,"speed":115}},"kind":"walk","offset":-2,"arm":true}
{"stage":"field","find":{"yes":{"p1":"late","liveD":"timely"},"limit":3}}
{"stage":"field","pair":97,"counterfactual":true}
{"stage":"field","tag":"hints","pair":97,"mode":"body/straight@33+sync+buffer+biased","trace":"liveD"}
'@ | node "$s/probe.mjs" $root
~~~

- `spec` 使用 [walk v2](../README.md) 配置。只算前 4 m 内至首触的前缀。保留 v2 的单胸 +6°、45° 视场、8×8 和物理模式。独立选项 `mount` 可填 `chest`、`forehead`（−8°）、`glance`，`kind` 可填 `static`、`walk`、`rough`。传感器曝光固定为四槽各 12 ms。外层 `offset` 是实际安装角误差，`wearSeed` 控制挂点，`spec.cfg.seed` 控制光子噪声。自定义单条用场景内的材料，批量几何实际目标反射率另见返回的 `unit.rho`。胸前 `arm:true` 加测肩部直通。
- 历史记录按 `stage` 和 `tag` 选择。默认 `tag=deploy`。`pair` 是从零起的配对条件序号，包含挂点运动和光学条件，区别于几何 `id`。直接定位对应数据块，检查输入和结果摘要，再用当前代码复算指定模式。若峰值仅有极小浮点变化，另给 `peakDrift` 计数。所有时刻、归因、类别和阈值跨越必须一致。
- `find` 只读计分块，按正例 `yes`、负例 `no`、`family`、`kind`、`mode` 过滤。默认各取记录的首个模式，支持 `limit` 和 `after` 翻页。正例状态有 timely、late、silent、unmatched，负例有 alert、quiet。
- `trace` 指定一个方法，输出 60 Hz 的风险请求、贡献位置、采集时刻和裁判归因。`frames:true` 另带逐帧深度输入，`frames:"signal"` 连同模拟净计数。`counterfactual:true` 只用于 field/head 主模式。原配对 `no` 改动了障碍位置，`alternate` 固定场景，只改身体动作。返回 null 表示给定动作集合未构造出反例。

## 用 64 格距离驱动真实时间顺序的算法

[feed.mjs](feed.mjs) 每行一次调用。起始行指定配置，后续从 0 秒按 60 Hz 给时钟，约 15 Hz 带一张 **已送达** 的完整测距帧。示例为所有区域深度 110 cm 的人工输入，不连接硬件。

~~~powershell
$lines = @('{"start":{"height":176,"mount":"chest","delay":33,"timing":"sync"},"policy":"R","pulse":"renew"}')
foreach ($i in 0..15) {
  $row = @{ t = $i / 60 }
  if ($i % 4 -eq 2) {
    $row.frame = @{ t = ($i - 2) / 60; pitch = 6; yaw = 0; roll = 0; depth = @(110) * 64 }
  }
  $lines += ($row | ConvertTo-Json -Depth 4 -Compress)
}
$lines | node "$s/feed.mjs"
~~~

- `frame.t` 是整帧最后曝光结束的时间，外层 `t` 是当前交付时钟。单位为秒，`delay` 单独用毫秒。距离使用行优先、左上开始的 64 格**光轴深度 cm**，无效值填 0。角度为曝光结束时估计的 pitch、yaw、roll，单位度，坐标约定见 [IMU](IMU.md)。传感器若输出斜距或不同分区顺序，需先按实测标定转换。此接口不把厂商原始数据自动当成上述输入。
- `timing` 选择 `sync` 用本研究假定的四槽、`mid` 用整帧中点、`end` 用帧末。安装位置可填 `chest` 或 `forehead`，身高以 cm 表示。处理器自己估速，无需人体真值。每条路线重新发 `start`，不跨路线保留旧点。如果启动失败，重新发正确的 `start` 后才能继续。
- 可选的 `start.board` 在静止时做[角度校准](FIXTURE.md)。传 `pitch`、`yaw`、`roll` 三个初始惯性角，`depths` 依次装五张各 64 格的参考板深度，`weight` 从 0、0.5、1 选一项。成功时额外返回 `alignment`，包含俯仰和偏航改变量（度）及平面拟合均方根误差（cm）。后续逐帧照常传未做此修正的角度。拟合失败会拒绝启动。权重 0 仍修正俯仰，不用板应省略整个 board。
- `policy` 默认 R。传入 `$root` 可用 `liveD`、`armD`，或需要模拟净计数 `frame.signal` 的 `regionalQ`。脉冲输出为可选项，详见[计时试验](PULSES.md)。每条返回 `health`（启动、收到有效帧、空帧、断流）、估速、数据年龄、报警值、触发通道。断流或无触发均不能推断前方畅通，左右强度也不提供绕行指令。
- ES module 直接用 [wearable.mjs](wearable.mjs) 的 `wearable(calibration,model,options)(now,packet)`，逐条调用时要保存工厂返回的同一个函数。需要先发快通道时传 `options.publish(answer,lane)`，同一时钟最多一次。若分开计算，[online.mjs](online.mjs) 的 `pointLane.begin` 有输出就立即发布，慢路完成后把带时戳的结果交给 `receive`，每个 tick 以 `finish` 结束。无权反复发布同一直接请求。模拟输入回归见 [feed-check.mjs](feed-check.mjs)。

## 重建、校验和批量回放

~~~powershell
# 当前证据只读校验
node "$s/verify.mjs" $root | ConvertFrom-Json | Select-Object trials,scores,excluded
node "$s/feed-check.mjs" $root field 48
node "$s/bench.mjs" $root 7
node --test "$s/*.test.mjs"

# 查看计划。去掉 --plan 才开始写新目录
$out = Join-Path (Get-Location) ('artifacts.local/work/replica-' + (Get-Date -Format yyyyMMdd-HHmmss-fff))
node "$s/rebuild.mjs" $out main 6 --plan
~~~

[重建脚本](rebuild.mjs) 提供三档。只需模型用 `models`。默认 `main` 重建 fit 和 field/deploy、主要对比和可见性。完整固定试验用 `study`，包含两轮复核、肩部小试和扩展诊断，跳过历史调参。新根目录必须为空。中断后同一命令加 `--resume`，要求已有计划与源码、Node 版本相容。旧实验目录不要覆盖。任务内只用本机 CPU，1–12 个工作线程且不超过平台并行度。用 [证据表](RECEIPTS.md) 区分开发选择和复核。

~~~powershell
# 在已生成模型的新目录里单独生成一批，再反复换算法
node "$s/record.mjs" $out field 6
node "$s/run.mjs" $out field deploy 6
node "$s/summarize.mjs" $out field deploy
node "$s/report.mjs" $out chest
node "$s/visibility.mjs" $out field 33
~~~

`record` 只生成测距。改决策用 [recipe.mjs](recipe.mjs) 增加新标签，再运行 `run` 和 `summarize`。原始记录中的 `actual`、真实人体轨迹、运动程序、反射率、几何标签只供渲染及诊断。线上比较从 [evaluate.mjs](evaluate.mjs) 的同包输入开始。每 48 趟一块，清单和块校验见 [pool.mjs](pool.mjs)。对照使用 [report.mjs](report.mjs)、[cross.mjs](cross.mjs) 或 [paired.mjs](paired.mjs)，只在条件、轨迹、配对关系和首触都一致时计差值。
