# 横向先聚合，跨帧再确认

2027-01-01 · EXPLORE · [比较计划](PLAN.md) · [实现](pooling.mjs) · [单测](pooling.test.mjs)

横杆能让邻近几格在同一距离分别亮一点。对每帧先查这几个微弱的反射能否连成线，再查前几帧的线能否解释为同一根逐渐靠近的杆。**过去的线只能给当前格作证。** 如果当前格里已经没有合格峰，就不能从旁边的亮点补出一格，也不能拿上次的点继续报。

## 输入与判断

- 每趟独立创建 `pooling(profile,{frames:3,cut:5})`。每次接收曝光时刻 t（秒）、64 个轴深 depth（cm）、[原 trim 窗](../filament/transport.mjs)的 576 个非负计数 counts、每个距离格的等效背景 ambient、测得的俯仰偏航侧倾角 attitude。输出若干 `[z,d,net]` 拼成的数组，每格至多一个，按原区号，d 是当前帧轴深，net 是当前格九个距离格扣背景后的净和。各格的原始主距离保留。若同格已有主距离，新峰须至少近 60 cm。
- 单格沿距离轴用[原读出](../filament/WEAK.md)的七格滤波与开方变换。仅在读到完整九格的范围内选当前区的局部极大值，响应至少 1.35、净和大于零。用正残差质心求当前轴深。输入和滤波边界均在零起算的行 1–3、列 1–6、距离格 16–47 内。单位、标定和门槛只适用于本合成模型。
- 以待验峰中心的前向距离及高度为起点，按 80、120、160 cm/s 三个固定假设回查连续曝光。各区按四个分时时槽的积分中点校正，启动前按 t=0 处理。用各帧的测量角和同一列的投影高度选择对应行，全段只用这一行，超出容差就中断。不使用真实或估计行速，不额外搜索侧移。水平段取包含当前区的连续 2 或 3 格，对应距离处做线性插值。各格贡献封顶 4。每帧要求最小贡献 ≥0.2、贡献和 ≥1.7 倍列数平方根、当前列贡献 ≥0.5 且 ≥行段平均的 30%。
- 之前任一帧的段和若超过当前段和的 1.25 倍就断开，降低历史亮背板冒充当前弱横杆的风险。前帧权重取当前与当时前向距离之比的平方并以 1 为上限。当前列跨帧的加权和除以权重的平方和开方后至少为 2.5。整段跨帧采用同样归一化再除以列数平方根，达到 cut 才通过。多种速度和线段择高，分数不能直接解释为概率。
- frames 是 1 至 4 的最大帧数。连续的短窗已足够强就可以立即输出。时刻倒退或重复会报错，间隔超过 1.25 个帧周期会清空历史。新方案只在旧报警沉默时补充。[评估器](evaluate.mjs)以到达时间判定，不回填过去的时刻。

## 小样本开发

原 main-all-far.arc.tile 中 9 个细杆块，每个背景和速度组合一块，共 144 对。另取 16 趟干扰。开发中比较过单区门槛、与邻区的相对亮度、较亮历史的截断和窗口长度。最初允许过去亮线无限制参与时，额外误报较多。预筛曾直接按区号把旧峰优先并入候选，以下重新按统一报警顺序复算。**同一批数据参与选型，不能当作独立验证。**

| 新增路径最长记忆 | 截止前有直接点 | 及时 / 144 | 误报 / 144 | 全程未报对 | 整对通过 | 提前 ≥1 秒 | 第一段合格 | 额外干扰报警 / 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 仅旧法 | 50 | 34 | 15 | 51 | 28 | 22 | 19 | 0 |
| 1 帧 | 53 | 37 | 15 | 49 | 31 | 23 | 22 | 0 |
| 2 帧 | 59 | 40 | 17 | 49 | 32 | 25 | 26 | 0 |
| 3 帧 | 61 | 42 | 17 | 49 | 34 | 26 | 27 | 0 |
| 4 帧 | 61 | 42 | 17 | 49 | 34 | 26 | 27 | 0 |

直接点包括普通距离、原弱峰和允许的新峰，由裁判事后检查目标邻近性。及时要求正确请求早至少 0.8 秒，第一段合格还要求首段就关联到目标，并且持续至少 0.2 秒。旧法本身已用上一帧核验。与相同算法的 1 帧相比，3 帧及时多 5 趟、误报多 2 趟。4 帧没进一步改善这些指标，故默认取 3 帧。短窗可能接纳错误的运动假设，尤其在亮背板、强干扰或姿态骤变时。完整配对比较应看主报告。

## 离线重放

从本目录用 Node 24 以模块模式执行下列脚本，依次打印策略、正例数、直接点、及时、误报、全程未报对、整对通过、提前至少一秒、第一段合格、干扰报警。

~~~js
import {join} from 'node:path';
import {read,json} from '../sweep/pool.mjs';
import {loadModel} from '../filament/scores.mjs';
import {summarize} from '../filament/report.mjs';
import {pooling} from './pooling.mjs';
import {evaluate} from './evaluate.mjs';
const root='../../../../../../artifacts.local/work';
const dir=join(root,'filament-20261230/records/main-all-far.arc.tile');
const opt=json(join(dir,'plan.json')).meta.opt,model=loadModel(join(root,'sweep-20261230'));
const channels=Object.fromEntries([1,2,3,4].map(frames=>['p'+frames,
  {make:profile=>pooling(profile,{frames})}]));
const rows=[0,10,2,12,4,14,6,16,8,180].flatMap(i=>read(dir,i))
  .map(e=>e.scenes.map((_,j)=>evaluate(e,j,{opt,model},channels)));
const {rod,quiet}=summarize(rows);
for(const [name,{n,timely,fp,lost,both,lead1}] of Object.entries(rod)){
  const key=name.split('/')[1],pos=rows.filter(p=>p.length===2).map(p=>p[0]);
  const first=pos.filter(x=>x.onset[key]).length;
  const points=pos.filter(x=>[x.views.run.point,x.points.trim,x.points[key]]
    .some(t=>t!==null&&t<=x.stop-.8+1e-8)).length;
  console.log(name,n,points,timely,fp,lost,both,lead1,first,quiet[name].fp);
}
~~~
