# 预触 2 · 无界面悬空障碍实验引擎

[三帧弱回波、无标记头位与共架滑移](continuity/RESULTS.md) · [快速对照和逐帧输入](continuity/README.md) · [背景误差](continuity/CALIBRATION.md)

[细暗杆、圆线和低成本头位定位](filament/RESULTS.md) · [台架与现有板卡](filament/BENCH.md) · [快速复算和逐帧输入](filament/README.md)

[单颗 8×8 的点快通道与占据辅助、头肩分层、晃动和输出时序](sweep/RESULTS.md) · [逐帧接口和单例重放](sweep/README.md)

[单胸 8×8 空间占据：与纯点强对照、开口、遮挡和安装误差](occupancy/RESULTS.md) · [单条路径对比](occupancy/probe.mjs)

[分区、走动估边和错角双机：47,616 次回放](triad/RESULTS.md) · [对照设计](triad/PLAN.md) · [单例重放](triad/replay.mjs)

[单胸前、双胸前与双肩的 15 万趟实验](mounts/RESULTS.md) · [配对设计和复跑入口](mounts/PLAN.md)

**先跑脚本，后看异常。** 默认走物理 dToF 路线；不启动 GUI、不读硬件、不访问网络。入口 [cli.mjs](cli.mjs) / [engine.mjs](engine.mjs) / [pretouch.py](pretouch.py)。标准库即可，Node 22+。旧版 [单杆台](../README.md) 保留，两个版本的坐标和结论不能混用。

[物理模型与原始来源](TOF.md) · [几何相机与反馈](SENSING.md) · [基准方案](BENCHMARK.md) · [耗时、结果与边界](RESULTS.md)

## 从仓库根直接调用

PowerShell 7。这里的 node 可能经过 .cmd 包装，**含引号的 JSON 用标准输入**，不要依赖 shell 原样转发引号。

~~~powershell
$w = 'research/active/hardware-bringup/pretouch/walk'
$out = Join-Path (Get-Location) ('artifacts.local/work/walk-' + (Get-Date -Format yyyyMMdd-HHmmss-fff))
New-Item -ItemType Directory -Path $out | Out-Null
$env:TEMP=$out; $env:TMP=$out; $env:TMPDIR=$out; $env:PYTHONDONTWRITEBYTECODE='1'
node "$w/cli.mjs" list
'{"scene":1,"motion":"return","until":"contact"}' | node "$w/cli.mjs" run -
'{"rho":0.15,"frames":16}','{"rho":0.02,"frames":16}' | node "$w/probe.mjs"
node "$w/cli.mjs" plan "$w/smoke.json"
node "$w/cli.mjs" sweep "$w/smoke.json" "$out/grid" --jobs 6 --chunk 4
node "$w/cli.mjs" find "$out/grid" late --limit 3
node "$w/diagnose.mjs" "$out/grid" 2 --hist
node "$w/cli.mjs" replay "$out/grid" 2 --out "$out/case-2"
node "$w/cli.mjs" verify "$out/grid"
node "$w/bench-cli.mjs" "$out/case-2/trial.json"
node --test "$w/*.test.mjs" "$w/../test.mjs"
~~~

- 单次：`run` 接收场景配置、浏览器导出的 trial.json 或 stdin。默认直行到终点。只要触前指标用 `"until":"contact"`。要看详细证据加 `--out 新目录`，此时会重走全程。默认定位关联首报、任意首报或截止时刻；`--at 1.5` 可改为指定秒。
- 交互搜索：`stream` 是常驻进程，每行一个 spec，返回一行 `{ok,result}` 或 `{ok:false,error}`，坏样例不打断后续请求。用 Python 的 `Simulator` 可免去重复启动开销。
- 扫描：参考 [smoke.json](smoke.json)。`plan` 只检查轴和计数。网格是笛卡尔积，最后一轴变化最快，编号从 1 开始。扫描默认首触停止；每块独立发布，工作线程动态领块，汇总按编号顺序；只在请求单例时保存详细帧。小计划可用 `--jobs 1` 避免线程开销。用相同命令加 `--resume` 跳过完整块；未发布的 .part 不参与复用。不要同时向同一目录写入。切换核心源码、计划、Node 版本或平台需另开目录。
- `find` 按结果查逐条记录，无需重算。`diagnose.mjs 目录 ID [--hist]` 仅重算指定行，先校验结果，再输出起报、最高分及关联首报**实际用到**的机位、区号、曝光结束 / 送达 / 使用时刻和光子计数。全用 0 起索引；页面行列从 1 开始。没有可追溯的点时返回 null，不编造漏报原因。
- `replay` 只重放指定条件，校验触前指标；产出 trial.json（配置和轨迹）、events.json（接触和计分）、trace.jsonl（60 Hz 输出和来源）、frame.json（选定时刻前最后送达的整帧，**不一定是促成警报的历史帧**）。`verify` 校验核心与计划签名、各块的行序、全量摘要及汇总，非再次求解。不要手工编辑已有目录。
- 静态探针 [probe.mjs](probe.mjs) 使用与光子台相同的 [station.mjs](station.mjs)。JSONL：`{"front":140,"h":5,"rho":0.15,"offset":0,"zone":28,"frames":16,"seed":17,"hist":true}`。近杆到镜头的前表面轴深、厚度均用 cm，偏移为该区高度的百分数，ρ 是 0–1 比例。远墙轴深 300 cm。还可设 noise / ambient / power / exposure；hist 只导出首帧 120 格。nearHalf / farHalf 按杆墙中点分箱，不是真实来源标签。均值、标准差只算有效轴深，双峰时看分箱，别只看均值。

## 改算法，不重算观测

从本目录用 ES module 导入，注册只读的同步函数。函数只收到当前姿态、刚交付的观测（无新帧为 null）和基线反馈。可以自己保留过去的观测。不要修改输入或从外部闭包偷读真值；这是接口隔离，不是恶意代码沙箱。

~~~js
import {simulate} from './engine.mjs';
const {policies}=simulate({scene:1,motion:'return',until:'contact'}, {
  policies: {
    // 一个消融示例：有新曝光时才准输出
    noHoldOutput(pose,frame,baseline) {
      return frame ? baseline : {left:0,right:0};
    }
  }
});
console.log(policies);
~~~

- 每步返回 `{left,right,source,part}`，分数 0–1；source 应为实际观测的世界坐标点，供事后关联，缺省只计任意报警。多个算法同帧计算。想让动作受反馈影响，用 `control(pose,frame,feedback)` 返回下一步 `{x,lean,duck}` 目标，运动限速照旧。control 不适用于已录制轨迹。详细调试用 `onStep({index,pose,frame,outputs,fresh,score})`；此回调含裁判信息，不能反送给策略。

~~~python
from pretouch import Simulator, sweep
with Simulator() as sim:
    for pitch in (0, 5, 10):
        print(sim.run({"cfg": {"pitch": pitch}, "until": "contact"}))
# sweep(plan_dict, output_directory, jobs=6, resume=False) 返回并行扫描摘要
~~~

## 场景与统计约定

- `scene` 为 0–7（见 list）、"random" 配合 sceneSeed，或自定义盒体数组。盒体为 `{id,name,x,y,s,w,h,d,rho}`，中心和全尺寸，ρ 缺省 0.5。顶层 rho 可一次覆盖全场，`edit:{"o1":{"h":2,"rho":0.02}}` 再覆盖单物件。网格轴支持 scene、sceneSeed、motion、rho、cfg.字段、edit.编号.字段。随机路线的几何种子和光子种子独立。
- +X 向右、+Y 向上、+S 向前，单位 cm、s。轨长 12 m，匀速；`motion` 可选 straight、demo（第 0 条路线的预设绕行）、return（第 1 条的回正脚本），或按行进距离递增的目标列表，如 `[{"s":100,"lean":-12},{"s":290,"lean":0}]`，x 身躯侧移、lean 头横移、duck 上身下移。五个椭球和静态盒体逐段连续求交，不模拟冲击力。摄像机按曝光结束前的历史插值三次，启动前视为静止。
- 默认 dToF 8×8、15 Hz；`cfg.physics=false` 切到几何相机（res=8/24/48）。数组改变会连带纵向视角变化。环境中仅目标盒反光；地板、装饰和人自身不反光。动作、测量误差及延时均为合成假设；详见 [TOF.md](TOF.md)。
- **止于第一次接触，或轨迹终点。** frames、valid 统计触前送达的帧及至少一个回波的帧，双肩按同一时刻一帧；zones、returns 按每个机位累计测区和有效区。任一侧分数 ≥0.45 算报警，requests 按起报次数，seconds 为提醒累计时长。first 是任意首报。仅当主导点距唯一一个障碍实体 ≤6 cm 时，才关联到该物体。related 是首次接触物体的关联首报，lead 是它到接触的秒数。此规则可能错配，部位不必一致，不能解释为命中概率。
- 有接触时，timely / late 用 0.8 s 工程线分开；silent 为触前无报警，unmatched 为报过但无关联。无接触时 quiet / alert 仅说明是否提示，不一概称为误报（人可能主动避开）。unassigned 为未能唯一关联的报警步数。网页「同轨对照」与 bench-cli 是较粗的六方案指标，首报不作物体关联，切勿混用。
- 可选网页只用于验算：按 [旧构建步骤](../README.md) 准备 deps 后执行 `node "$w/../build.mjs" $out --walk`。打开 Walk.html，把 trial.json 拖到页面。全套批量、探针及测试都不依赖这些包。
