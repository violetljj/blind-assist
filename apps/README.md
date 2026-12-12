# 独立应用和测试模块

想改首页“开始辅助”“融合演示”或“数据采集”？它们在根目录的 [`app/`](../docs/CODE_MAP.md)，不在这里。这里的模块单独构建，测试结果不会自动改变主应用。

## 看演示或采数据

| 想做什么 | Gradle 模块 |
| --- | --- |
| 手持手机试 EgoClear，录一段供电脑回放。模型需要另行部署，见[说明](../research/active/egoclear-v0/README.md)。 | [`:egoclear-demo-app`](demos/egoclear-demo-app/) |
| 给物品起名、拍摄教学样本，再让手机辨认 | [`:teachable-object-app`](demos/teachable-object-app/README.md) |
| 看 HFTF 深度演示 | [`:hftf-depth-demo-app`](demos/hftf-depth-demo-app/) |
| 在相机安装高度已知时采集 | [`:known-height-capture-app`](demos/known-height-capture-app/README.md) |
| 记录寻找目标的任务 | [`:goal-capture-app`](demos/goal-capture-app/README.md) |
| 看语义锚点演示 | [`:semantic-anchor-demo-app`](demos/semantic-anchor-demo-app/) |

EgoGeom 例外：它在[主应用的调试包](../research/active/egogeom-omni-v0/README.md#怎样打开手机上的调试页)里，不是独立 APK。

## 跑测试或比较模型

| 目录 | 模块 | 用途 |
| --- | --- | --- |
| `benchmarks/` | [`:device-benchmark`](benchmarks/device-benchmark/) · [`:ustrf-shadow-benchmark`](benchmarks/ustrf-shadow-benchmark/) | 同设备比较；单独评估 USTRF，不改变主应用判断 |
| `canaries/` | [`:hftf-device-canary`](canaries/hftf-device-canary/) · [`:egoclear-device-canary`](canaries/egoclear-device-canary/) | 用小规模真机测试检查模型能否运行 |
| `canaries/` | [`:hftf-metric-depth-canary-core`](canaries/hftf-metric-depth-canary-core/) | 在 JVM 上测试深度计算 |
| `candidates/` | [`:npu-candidate`](candidates/npu-candidate/) | 单独试验手机神经网络加速器（NPU）方案 |

新实验按用途放进上面对应的目录，在 [settings.gradle.kts](../settings.gradle.kts) 注册，不在仓库根目录另开工程。主应用的实现放在 `app/`、`core/`、`feature/`，不能让 `:app` 暗中依赖这里的模块。

普通克隆把构建结果放在各模块的 `build/`；使用外置目录时看 [`artifacts.local/work/gradle-build/`](../docs/LOCAL_ARTIFACTS.md)。
