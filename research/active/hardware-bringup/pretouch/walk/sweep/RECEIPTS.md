# 证据与复算范围

2026-12-30 · EXPLORE · [主表与三问](RESULTS.md) · [复跑](README.md) · [开发边界](DEVELOPMENT.md)

本机根目录 `artifacts.local/work/sweep-20261230/`。Node v24.24.0，CPU 工作者最多 12 个。共 **80,000 趟**光学记录（含训练、旧几何再生成和开发），到达本轮上限。回放共 **11,253,088 条有效计分**，一条对应同一趟、某种输入处理和某个算法的组合，反复评分不会扩大样本。首轮固定在 `e21b4280`，第二轮 `d55e2542`，额外擦肩组 `dbf1a976`。相对位置诊断 `9db7df24`、在线输入复核 `7db78d50`、脉冲试验 `cadda8c9` 和角度校准 `44a4a2f9` 复用已见记录。

## 批次

以下来自本机 `audit-fixture.json`。物理阶段合计 137.15 秒，有效的批量评分 1,557.09 秒。均为各自运行记录的墙钟时间之和，可能重叠，未含训练、诊断、复核或单例工程测试。启动 HEAD 只记录当时的工作背景，迭代时有尚未提交的变更。确切源码指纹见各批 `plan.json`，有序数据块校验值与整批摘要见 `run.json`。表中只列光学数据摘要前 12 位。

| 录制 | 趟 | 启动 HEAD | 物理摘要 | 物理秒 | 有效计分标签 | 计分条数 | 计分秒 |
|---|---:|---|---|---:|---|---:|---:|
| bands | 3840 | 0391800b | fe0629941a41 | 8.55 | physical, timing | 122880 | 24.67 |
| dense | 3840 | 0391800b | 756308ec08e6 | 6.36 | physical | 15360 | 4.19 |
| exam | 13824 | e21b4280 | 3a0b5c71024c | 11.82 | contest, dispatch, echoes, limited, retime, wear | 2419200 | 302.78 |
| field | 9216 | d55e2542 | dff01485739a | 21.41 | arm, contest, deploy, dispatch, fixture, hints, layers, repeat, retime, travel | 2276352 | 529.02 |
| fine | 3840 | 0391800b | 24c8d8b6ef5b | 13.29 | physical | 15360 | 3.66 |
| fit | 9600 | 163ce919 | 42598176fa46 | 14.29 | — | 0 | 0.00 |
| four | 3840 | 0391800b | f026d4faf261 | 8.62 | active, anchor, arm, dispatch, gains, margins, physical, repeat, retime, timing, travel | 1804800 | 174.29 |
| glance | 360 | 6079a654 | 0052a3e085a2 | 1.20 | anchor | 10080 | 3.20 |
| head | 6120 | d55e2542 | 05a0d04dc51a | 14.97 | deploy, hints, travel | 838440 | 251.97 |
| headlow | 792 | be69734a | 66eea165fe16 | 2.17 | anchor | 22176 | 5.84 |
| headmid | 792 | be69734a | cb6dda63d580 | 2.14 | anchor, margins, travel | 237600 | 23.80 |
| headzero | 792 | be69734a | 646f546bff49 | 2.35 | anchor | 22176 | 7.38 |
| lab | 3840 | 163ce919 | de5af64e6313 | 3.14 | active, body-local, border, dispatch, mount-pilot, pose-pilot, retime, routing, screen | 1808640 | 99.84 |
| legacy | 2304 | 163ce919 | aa0691b6a906 | 2.67 | border, routing, screen | 688896 | 23.25 |
| short | 3840 | 0391800b | f49f55df07a9 | 10.53 | physical, timing | 122880 | 23.16 |
| shoulder | 104 | dbf1a976 | b03470345499 | 1.17 | arm, repeat | 1144 | 1.27 |
| stress | 9216 | d55e2542 | 7d1420424ea1 | 8.58 | contest, dispatch, retime | 728064 | 53.09 |
| twins | 3840 | 6e128c24 | 4e731d571c2d | 3.88 | contest, echo-pilot | 119040 | 25.68 |

- `records/<批次>/` 存测距块。计分块、汇总 `summary.json` 在 `results/<批次>/<标签>/`，配对比较另见 `results/contrast-*.json`。第一版 `lab/body-pilot` 未正确把局部支撑点变换到世界坐标，61,440 条计分全部排除，改用 `body-local`。错误记录留存供追溯。
- `balance` 与再提取的 `certify` 训练特征摘要均为 `2f4ad6cd82e10dcc0a2201ddae7bde1133136427f90efd345b2b890047cbd739`。185,426 行，正 92,447 行。两种模型各 48 轮、深度上限 4。重新训练后与 [锁定值](choices.mjs) 相同，db 为 `66bedf40fe790087f0e411c1b17ac64a24ab639f4d7561f2f809c864ea1c029a`，qb 为 `c9cd848e4acb8df641c79d7187647e42f3c952c3490e72697f6594d5cf653c6a`。另做隐藏动作训练试验，`masked` 和 `maskedCheck` 均为 `2476e5e5cd9786f8b568697547356957a6a3e2177ff98f477789242a3a57a5ac`。
- [整批审计](verify.mjs) 校验每个存储块。18 批各抽中间块前两趟再渲染核对输入。对 exam、stress、field、head、shoulder 的 24 个计分批次，从逐趟结果重算整张汇总并分别再跑一对。没有逐趟重建 80,000 次光学过程。
- [在线输入核对](feed-check.mjs) 在 field、head 的 p1、R、liveD 上复算 15,336 趟，2,650,899 个时钟，660,771 帧，46,008 条计分。只需安装配置、时钟、姿态与 64 格深度。3 条峰值差 ≤2.23×10⁻¹⁶，报警与时刻均一致。分项见 `results/{field,head}/feed-check.json`。同目录下另有 `anatomy.json`、`invisible.json` 和 `hints/changes.json`。脉冲在 `results/{field,four,shoulder}/pulse-study-bounds.json`。
- [旧记录复核](migration.mjs) 检查修正身体原点运算次序后可能受影响的路径，另含早期速度试验。结果见 `migration-{bands,four,field}.json`。34 组、672,162 条中，1,182 条仅峰值有机器精度差，最大 2.00×10⁻¹⁵。[比较器](precision.mjs) 只允许 peak、earlyPeak 在 10⁻¹² 内浮动并要求不跨阈值，时刻、归因、报警和其余字段无差异。

## 开发机回放耗时

[bench.mjs](bench.mjs) 单线程，Intel Core Ultra 7 251HX，`node "$s/bench.mjs" $root 7`。field 六个分散的数据块，共 288 趟、12,117 个新帧时刻、36,543 个其余时钟。预载输入，热身一次再轮转执行七次，按摊销每帧成本取中间一轮。完整各轮在 `bench-current.json`。摊销项把没有新帧时的判断成本也计入，P95 只统计新帧调用。微秒级计时存在噪声。

| 算法 | 每帧摊销 μs | 新帧 P95 μs | 第一次激活来自快通道 / 激活趟数 |
|---|---:|---:|---:|
| p1 | 2.11 | 1.80 | — |
| 独立快通道 | 3.12 | 2.80 | — |
| 单独空间计算 | 20.48 | 48.90 | — |
| R | 8.16 | 16.70 | 38 / 164 |
| liveD | 22.12 | 50.20 | 6 / 156 |
| armD | 23.70 | 52.40 | 55 / 160 |
| regionalQ | 22.49 | 51.50 | 5 / 150 |

不含初始化、测距模拟、惯性估计、组包投影与估速、通信或振动。db、qb 序列化为紧凑 JSON 各 31,215、31,890 字节。文件字节数不代表运行内存。本机计时不能代表单片机或整机时延。
