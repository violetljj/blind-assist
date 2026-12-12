# 下载的文件、模型和实验结果放哪儿？

**统一从仓库的 `artifacts.local/` 进。** 主力机上它指向 F 盘，与[毕设工作区](WORK_LINES.md)共用存储，不共用操作授权。别在 E 盘另建同名实体目录。

## 先找现成的

在仓库根目录运行。前两条只读，不下载文件、不登记使用，也不遍历数据集内部。

```powershell
python tools/data/asset_catalog.py find unidepth
python tools/data/asset_catalog.py find egogeom
Get-Item -LiteralPath artifacts.local | Select-Object FullName, LinkType, Target
```

- 找到 `models/…` 后先确认权重在，`receipt_only` 表示上次只登记到凭据或清单。部署见[融合模型](HARDWARE_OBSTACLE_DEMO.md#安装融合模型)。
- 查某次运行，找 `work/<任务名>/` 和 `evidence/<任务名>/`。目录存在不代表数据齐全，也不代表它可以用作新的测试样本。用作实验输入时，按[资产说明](asset-management/README.md)核对内容和使用记录。
- 主应用 APK 在主力机的 `artifacts.local/work/gradle-build/app/outputs/apk/`，普通克隆默认在 `app/build/outputs/apk/`。正式留存按 [APK 归档](APK_ARCHIVE.md)办理。

## 新文件放在哪个目录

| 目录 | 放什么 |
| --- | --- |
| `models/` | 权重、标定参数、可复用的模型导出及来源凭据 |
| `downloads/` | 能按 URL、哈希和下载记录重新取得的原包 |
| `evidence/` | 采集原件、数据清单、许可、实验结果、失败记录和恢复凭据 |
| `work/` | 构建、中间特征和每次运行的独立工作目录 |
| `tmp/` | 任务临时文件、锁和待交接材料 |
| `presentations/` | 本地演示稿备份 |

新任务在相应目录下按主题和运行编号分开存，不覆盖旧结果。可复用的输入用[共享资源库](RESOURCE_FABRIC.md)按内容编号引用。新接入一份稳定资产，可用下面的命令补登，不必全盘重扫。把末尾换成真实目录：

```powershell
pwsh -NoProfile -File tools/ba.ps1 assets base --path artifacts.local/models/my-model
```

历史 `datasets/`、`nearfield/`、`hardware-bringup/`、`unreal/` 等目录仍有调用方。旧命令中的 `test-artifacts.local`、`.downloads`、`work`、`tmp` 可能是联接，统计时不要再加一次。新代码直接写 `artifacts.local/…`。

## 怎么瘦身

**长期留数据、结果和复现所需的材料，不为省一次计算保留整个工作目录。** `work/` 也有唯一原件，不能整目录当缓存。

| 何时处理 | 处理办法 |
| --- | --- |
| 开始前 | 原件只存一份，按版本引用。把可重算特征、中转包与结果分开；能流式处理就不落整批副本。 |
| 结果落盘 | 保留原始和封存数据、逐样本预测与分数、失败记录、实测证据、最终模型和关键基线。沿用原记录，写明代码版本、参数、环境、种子、输入划分和校验值。 |
| 最后一次使用后 | 在已有授权内清掉可重建的预处理、临时特征和传输副本。仍有具体使用者或承担旧回执恢复的，记明依赖，别删。 |
| 版本更替 | 对旧模型和转换件先查部署、回退、历史对照及复现引用。闲置版本优先原位无损压缩并复核内容。归档副本先验证，不默认删除源文件。 |

同一批用一份清单，不重复确认。清理前核对两仓引用、归属、文件身份、占用和重解析点，留路径、字节数、SHA-256、保留源和恢复命令。传输包先重组比对整包哈希；可重算缓存核实上游和生成环境，恢复到新目录，数值不符不能替代历史证据。重跑训练、重新下载或“名字像缓存”都不是恢复证明。

找不到旧文件，按目录名查本机 `artifacts.local/cleanup-records/` 及 `evidence/` 的清理回执。历史清单不是新授权；不确定的先保留，继续处理已核实项。

## 联接和构建出问题时

主力机应显示 `Junction` → `F:\ba-data\blindassist-artifacts-20260805`。报告容量时给出逻辑入口、物理盘和 F 盘可用空间。目标不符只停有关写入，核实后再恢复。副机按[副机说明](operations/WORKER_HANDOFF.md)使用自己的数据盘。

- 外层 CARLA 入口指向 `artifacts.local/runtime/carla-asset-library/`；外层产物和临时入口分别指向 `legacy/outer-workspace-artifacts/` 和 `tmp/outer-workspace/`。登记过的 worktree 用独立联接指向 `artifacts.local/worktrees/<worktree>/`。调整后运行 `pwsh -NoProfile -File scripts/check_repo_hygiene.ps1`。
- JDK、SDK 等共享工具在 `E:\codex-tools\projects\blindassist\`。模块 `.cxx/` 是机器绑定的构建缓存，不提交，也不顺手清空。根目录不能留 native 编译产物；确需迁移时保留原路径、长度和 SHA-256。
- [旧入口完整映射与 7 月清理记录](https://github.com/violetljj/blind-assist/blob/0ae97d147a65efa64a6e9c8d390ec9d60720c297/docs/LOCAL_ARTIFACTS.md)仅供追溯。
