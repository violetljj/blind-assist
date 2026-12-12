# 怎么查已有的数据和模型？

先查本机目录，再查总账。新下载的文件可能还没入账，旧账上的路径也可能已经失效。**“文件还在”和“能拿来做一次全新的测试”是两个问题。**

```powershell
python tools/data/asset_catalog.py find unidepth
python tools/data/asset_catalog.py find --root datasets
```

`find` 默认汇总 `datasets`、`models`、`downloads`、`evidence` 的直接子项。带关键词还会找 `work` 下的工作目录，例如 `find egogeom`。用 `--root work` 可单独查。按路径匹配，不分大小写，不打开载荷，不建库或改账。列表默认最多 50 项，可加 `--limit 100` 或 `--json`。汇总不随关键词变化。

- **已登记**：同名路径在账上标为存在，没核验内容。表头时间是全账最近一条记录，不能当作全盘扫描时间。
- **`receipt_only`**：上次登记时只有凭据或清单，不是已安装的权重。**`working`**：工作区里的临时或派生文件，只列位置，不算缺账。
- **未登记**：目录里有，总账里没找到。**账实不符**：登记状态与路径现状不同。
- **未核对**：没有总账，或只有更深层的登记。别名和策略排除的路径单列为**跳过**，不算缺账。读库失败或 WAL 仍有数据时会报错，等写入方关闭后再查，不要删日志。

| 想做什么 | 从哪里开始 |
| --- | --- |
| 查看历史登记详情 | `python tools/data/asset_catalog.py list --root datasets --state present --limit 50`。只列账上前 50 项，不查磁盘。 |
| 找 UE 场景和采集数据 | [按任务选数据](UE_REUSE.md) |
| 让新实验读取一份旧数据 | [按编号取路径并登记用途](#统一解析与自动消费记录) |
| 判断两个文件是否相同 | [对比内容校验值](#内容校验与重复识别)，不能只比名称、大小和修改时间。 |
| 查一份数据能否再用于确认结果 | [看以前怎么用过](#证据权限分类与旧总账迁移)，不根据存放目录猜。 |
| 决定新文件放在哪儿 | [本地目录说明](../LOCAL_ARTIFACTS.md) |

## 系统边界

```text
artifacts.local 下的稳定资产
        ↓ 只登记位置，不复制原文件
master-assets.sqlite3 文件总账
        ↓ resolve 时记录 consumer / purpose
记录实验读了什么、产生了什么
        ↓
共享文件和缓存、难例库、实验结果
        ↓
判断哪些必须保留、哪些可归档或重建
```

三个脚本各管一件事：

- [asset_catalog.py](../../tools/data/asset_catalog.py) 负责查询和登记文件，记录谁用过原文件、又生成了哪些新文件。
- [resource_fabric.py](../../tools/data/resource_fabric.py) 让多个实验按内容编号复用原文件、缓存和难例。实验目录只保留参数、结果和引用，引用会同步到总账。
- [asset_runtime.py](../../tools/data/asset_runtime.py) 在标准 DTR/L10 命令运行前登记输入，结束后登记结果、缓存、难例和成败记录，再同步、核对变动过的条目。

跟踪的分类策略位于 `data/asset-management-policy.json`；生成的数据库与报告位于：

```text
artifacts.local/evidence/resource-fabric/catalog/master-assets.sqlite3
artifacts.local/evidence/resource-fabric/reports/assets/current/
```

## 两级身份

给几百 GiB 的文件建立索引时，可以先记录基本信息，再按需读取内容：

| 身份强度 | 含义 | 用途 |
| --- | --- | --- |
| `metadata` | 稳定 locator、文件清单、字节数、mtime 指纹 | 先定位文件并记录使用情况，不必复制文件 |
| `content` | 每个文件 SHA-256 与目录树 SHA-256 | 不可变资产校验、跨路径去重和 sealed 引用 |

`metadata` 不是内容相同的证明。重要资产通过 `hash` 增量升级到 `content`；已进入
resource fabric 的对象和缓存会直接以内容身份导入。

## 管理范围

默认全量登记稳定根的每个直接子项，包括 `datasets`、`models`、`evidence`、
`downloads`、`knowledge`、`sources`、`external`、`synthetic`，以及其他历史根。
暂时分不清用途的旧文件也保留，标为 `legacy_unclassified`，以后再补负责人、用途限制和重建方法。

以下动态根只登记排除原因，不扫描为长期资产：

```text
cache/ runtime/ runtimes/ work/ worktrees/ tmp/
gradle-home/ tools/ vendor/ logs/ failed_runs/ crash-diagnosis/ transfer/
```

`managed_assets` 是精确例外：它只扫描 policy 明确列出的稳定 locator，不会打开该
动态根的其他兄弟目录。目前 `runtime/carla-asset-library` 以一个复合 CARLA 资产库
纳管；CARLA 进程、临时缓存和其他 runtime 仍然排除。复合资产通过 Git 跟踪的
`semantic_profile` 展开成可单独解析的语义组件，而不复制或拆散原目录。

顶层 junction/reparse alias 不跟随，避免重复计数或越过 `artifacts.local` 权限边界。
扫描期间消失的活跃文件会计数为 `vanished_entries`，不会伪装成稳定资产。

### CARLA 与 SEVN 的真实语义资产

- `datasets/sevn` 最初用同卷 NTFS 硬链接接入六个上游文件，共 `29,684,140,135` 逻辑字节。
  2026-09-24 清理时已移去两份图像载荷。目录仍在不代表能回放；恢复方法见本地
  `datasets/sevn/PAYLOAD_REMOVED_20260924.md`，不要把缺失文件误判成评测失败。
- 这六个文件不是一个模糊“数据集”：`coord.hdf5` 是 4,988 帧本地 ORB-SLAM2 位姿，
  `graph.pkl` 是同一批 frame id 的 4,988 节点/6,366 边连通人行道图，
  `images.hdf5` 是 `4,988 x 84 x 224 x 3` 低分辨率全景，
  `high-res-panos.zip` 是 4,988 张 `3840 x 1280` RGB 全景，`label.hdf5` 是门、门牌号、
  街牌的 evaluator 标注，Zenodo JSON 是来源与许可凭据。前四者的 frame id 已核验
  完全对齐；标注只覆盖其中 1,570 帧，不能伪装成 runtime observation。
- SEVN V1 与地址/全景不相交 V2 面板均已打开，因此 policy 将该资产固定为
  `development_consumed`。它仍可用于特征缓存、难例、回归和 Development 实验，
  但不能重新解释成 fresh confirmation 数据。
- `runtime/carla-asset-library` 不是单一数据集。它包含 CARLA 0.9.16 executable 与
  Unreal world 资产、Town 地图/OpenDRIVE/HD point cloud、车辆/行人/道具/天气蓝图，
  Python client 环境，场景/布局/actor 注册表，以及 21 个实际存在的场景与实验包。
  采集数据按 exact CARLA frame id 对齐 wearable RGB、metric depth、instance
  segmentation、witness RGB、相机位姿/标定、actor state、visibility/contact/occlusion
  truth；后几项属于 evaluator-only 特权信息。
- C4 多地图场景包单独登记了 6 张地图、8 类场景、8 个 layout、16 个 episode、
  24 个 fresh-server sensor shard、40 类注册资产和 119 个 actor placement。场景类是
  `narrow_alley / mall_exit / parking_lot / bus_stop / construction_zone / rainy_night /
  backlight / crowded_pedestrians`，不是从目录名猜出来的泛化标签。
- CARLA 复合库同样是 `development_consumed`。模拟器运行文件本身标为
  `not_applicable`，场景/传感器/evaluator 包分别带自己的证据角色和 claim ceiling；
  具体实验结果的上限继续由 manifest 与 canonical evidence 决定。
- Git 中的 CARLA 场景协议/生成器由 Git 版本控制；生成的场景、传感器 payload、
  结果与证据继续位于 `evidence/...` 或上述复合资产库。运行时二进制可复用，但不
  因此获得证据权限。

## 建账和报告

### 哪些操作会自动记录

通过 `tools/ba.ps1 run` 执行下面的 DTR 和 L10 命令时，无需手动逐项登记。示例沿用旧目录，需换成实际路径和缓存编号；L10 已暂停，保留命令供复查：

```text
声明输入资产/路径/缓存
        -> 确认输入版本，记录读取和缓存命中情况
        -> 直接运行原评测程序，不通过 shell
        -> 收集结果、共享缓存和难例
        -> 更新有变动的条目和文件来源关系
        -> 更新报告、核对总账，记录成功或失败
```

```powershell
pwsh -NoProfile -File tools\ba.ps1 run research-dtr-r0 `
  -EventInput artifacts.local\datasets\my-events\events.jsonl `
  -AssetInput sevn-panos=datasets/sevn#high-resolution-panoramas

pwsh -NoProfile -File tools\ba.ps1 run research-l10-r0 `
  -AssetInput sevn-graph=datasets/sevn#navigation-graph `
  -CacheInput 'pano-features=<cache-key>' -- --episodes 25
```

不指定 `-ResultOutput` 时，评测程序把结果写到本次实验目录的 `result.json`。用 `-RunId` 指定运行编号。若该编号已有最终结果，或上一次运行状态不明（`in_doubt`），程序会拒绝自动重跑，以免重复记录。

如果结果中有 `asset_lifecycle.hard_cases`，系统会把筛选条件和文件引用加入难例库。命令失败也会留下记录，但不会把执行错误算成模型判断错误。

下列命令会写入总账。日常只同步共享索引、生成报告并核对已登记路径；不自动发现新目录。补登一个已核实来源和归属的目录时，换成实际路径，可重复传入 `--path`。即使指定单个文件，也会登记它所属的整个资产单元：

```powershell
pwsh -NoProfile -File tools\ba.ps1 assets base
pwsh -NoProfile -File tools\ba.ps1 assets base --path artifacts.local/models/my-model
```

只有接入一批外部遗留资产或做迁移里程碑时才执行全量发现。它会改写缺失状态，不会自动刷新报告。PowerShell 里直接运行 `.\tools\ba.ps1 assets base -- --full` 也可以；用 `pwsh -File` 时不要多写中间的 `--`：

```powershell
pwsh -NoProfile -File tools\ba.ps1 assets base --full
```

`scripts/check_repo_hygiene.ps1` 会阻止官方 DTR/L10 入口绕过 lifecycle runtime。
历史上直接调用 evaluator 的脚本仍需逐步迁移；它们不会因本次改造被伪装成已自动纳管。

从仓库根运行：

```powershell
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py discover
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py classify-authority
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py classify-authority --apply
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py report
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py verify
```

`discover` 是零拷贝操作：不移动、不删除、不重写资产，只更新本地 SQLite 总账。
它会同步 resource fabric 的资源、缓存、薄实验和难例引用，并从 Git 跟踪的代码、
配置和文档中提取现存 `artifacts.local/...` 依赖。报告中的 bytes 是逻辑引用大小，
不等同于 NTFS 去重或 hardlink 后的物理占用。

单独刷新代码引用或查询资产：

```powershell
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py references
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py list `
  --root datasets --state present --limit 50
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py list `
  --evidence-status unknown --limit 50

E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py components datasets/sevn
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py components `
  runtime/carla-asset-library

E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py resolve `
  datasets/sevn#high-resolution-panoramas `
  --consumer '<run-id>' --purpose observation-input

E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py resolve `
  runtime/carla-asset-library#dtr-carla-c4-multimap `
  --consumer '<run-id>' --purpose multimap-scene-input
```

`asset#component-key` 返回组件的真实文件/目录、组件内容或 metadata 身份、数据角色、
证据状态和 claim ceiling，并把组件键写入 usage event。这样实验复用的是“SEVN 高分辨率
全景”或“CARLA C4 多地图场景包”，不再只是消费一个无法解释的大目录。

引用被区分为精确资产、根级、模板、已知根内缺失 locator 和未知旧根。后两类是调用
迁移或历史恢复待办；对 excluded 动态根的根级引用不会被错误当成长期数据资产。
2026-08-31 的 106 条 unresolved 基线已在
[`data/asset-reference-migration-20260831.json`](../../data/asset-reference-migration-20260831.json)
逐 caller 登记：物理存在但被策略排除、兼容 alias、历史/封存记录、计划输出、测试
fixture、已迁移活动调用方与真正缺失依赖分别计数；历史记录不为降低报告数字而改写。

## 证据权限分类与旧总账迁移

`evidence_status` 说明这份数据还能用来证明什么。`usage_events` 记录谁在什么任务中用过它、是否看过答案。两者分开记：模型用过，不代表它是一批看过答案的样本；拿到原始录像，也不代表可以用它做正式测试。

| 状态 | 怎么理解 |
| --- | --- |
| `not_applicable` | 模型、代码等本来就不是测试样本，不适用这套划分。 |
| `source_material` | 只是原始材料。是否能做独立评测，要按具体实验另行判断。 |
| `reserved` | 方案已明确留用，但尚未允许作为全新样本打开。 |
| `fresh` | 方案和样本身份都已确认，尚未查看结果。自动分类不能授予这一状态。 |
| `development_consumed` | 开发时已经看过结果或答案，不能改回 `fresh`、`reserved` 或 `sealed_final`。 |
| `sealed_final` | 按正式方案封存，不可逆，也不能由自动分类产生。 |
| `diagnostic` | 只能查问题、验证机制，不作独立确认。 |
| `unknown` | 依据不足，保留文件并列入待核对清单。 |

重新扫描不会把旧清单中的 `unknown` 自动改掉。先运行 `classify-authority` 查看预计会改多少项。确实要更新时才加 `--apply`。每项改动同时写入状态变更记录和 `authority_classifications` 表，保留规则编号、来源、理由、依据和策略文件的 SHA-256。

自动分类只认以下依据：

1. 文件类型能明确判断它是代码、模型等（`not_applicable`），或只是原始材料（`source_material`）。
2. 项目状态、研究决定、DTR 或 L10 的指定文档直接引用了这份结果的存放路径。
3. 结果文件、报告或运行记录中明确写了已使用、仅限开发或仅限诊断，并记录了该文件的 SHA-256。
4. 路径与规则逐字匹配，同时在指定文档里找到了规则要求的全部文字。

目录名带 `fresh`、`sealed` 或 `final` 不能改变用途。自动分类不授予 `reserved`、`fresh` 或 `sealed_final`，迁移也不会改写原有的 `development_consumed` 或 `sealed_final`。

`report` 额外生成：

```text
artifacts.local/evidence/resource-fabric/reports/assets/current/evidence-authority-queue.json
artifacts.local/evidence/resource-fabric/reports/assets/current/evidence-authority-queue.md
```

它们按“空资产无可检查断言 / evidence 未被当前 authority 引用且无显式断言 /
legacy 需人工裁决 / 无匹配规则”分组，并列出每个仍为 `unknown` 的 locator。队列是
待裁决清单，不是删除、归档或自动降权清单。

## 统一解析与自动消费记录

新实验不得继续把资产路径写死在实现里。运行前通过 locator、asset id、唯一名称
或 content id 解析：

```powershell
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py resolve `
  datasets/my-dataset-v1 `
  --consumer l10-example-v1 `
  --purpose observation-input `
  --experiment-id l10-example-v1
```

返回值包含绝对路径、资产身份、证据状态、存储状态和本次 usage event id。传入
`--consumer` 与 `--purpose` 时会在同一事务中自动记录消费；两者必须同时提供。

读取公开输入通常使用默认 `--evidence-effect none`。打开 Development truth、结果
或其他会消费证据权限的内容时必须显式声明：

```powershell
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py resolve `
  'asset:<id>' `
  --consumer dtr-example-v1 `
  --purpose development-truth `
  --evidence-effect development_consumed
```

一旦任意生命周期事件把资产标记为 `development_consumed`，后续扫描、重新登记或
手工 transition 都不能把它恢复为 `fresh`、`reserved` 或 `sealed_final`。存储状态
仍可在 `active`、`shared`、`sealed_cold`、`rebuildable` 之间独立变化。

无法通过 resolver 的旧调用方可先显式记账：

```powershell
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py consume `
  datasets/my-dataset-v1 `
  --consumer legacy-evaluator `
  --purpose disclosed-development-replay
```

## 派生关系

输出落盘并被 `discover` 或 `register` 登记后，记录它由哪些输入产生：

```powershell
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py derive `
  --output datasets/my-normalized-v1 `
  --input datasets/my-raw-v1 `
  --transform normalize-observations `
  --transform-version v1 `
  --producer research/active/l10-r0/normalize.py `
  --parameters-json '{"size":518}'
```

`derive` 会原子写入 derivation 和输入 usage events。可同时绑定 code/config SHA-256、
实验 id 和 evidence effect。resource fabric 的共享 cache 会自动生成同类派生记录。

## 内容校验与重复识别

对已经静止且需要跨路径去重或 sealed 引用的资产执行：

```powershell
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py hash `
  datasets/my-dataset-v1
```

文件资产得到 `sha256:<digest>`；目录得到与 resource fabric 兼容的
`tree-sha256:<digest>`。相同 content id 只说明字节和相对文件树相同，不自动授权
删除任一路径。清理仍必须检查活跃 consumer、证据角色、重建来源和明确白名单。

## 单项零拷贝登记

新文件不必等到下次扫描再登记。以下是旧版 L10 示例，`reserved` 仅用于实验方案明确保留的数据，不能照抄到任意新数据上：

```powershell
E:\codex-tools\bin\python.cmd tools\data\asset_catalog.py register `
  artifacts.local\datasets\my-dataset-v1 `
  --kind dataset --asset-class data `
  --evidence-status reserved --storage-status active `
  --owner l10-r0 `
  --retention-reason "fresh source for the declared gap" `
  --claim-ceiling "Development admission pending"
```

登记只读取文件信息并更新总账，不复制文件。

## 每项资产必须最终回答的问题

- 文件在哪儿？怎么确认是同一份内容？看 `asset_id`、路径、内容编号和校验方式。
- 谁负责，来自哪里，采用哪个版本和许可？为什么保留？
- 谁用过它，做了什么，有没有看过答案或结果？
- 生成它时用了哪些输入、模型、代码、配置和参数？
- 现在能用于哪些实验，结论能说到哪一步，文件怎样保存？
- 能重建吗？用什么命令，要花多少时间和算力？
- 还有程序在用吗？别处是否有内容相同的文件？

报告会列出尚未分类、用途或保存状态不明、没有使用记录、找不到文件以及内容重复的条目。**这些都是待核对项，不是删除清单。**

## 新实验的最低接入规则

1. 先登记需要长期保存的输入。对不应再改动的关键文件计算内容校验值。
2. 代码通过 `resolve` 指定 `--consumer` 和 `--purpose`，取路径并登记用途。
3. 有明确下游的预处理和特征按内容复用，记录最后一个使用者；不为每轮复制整份缓存。
4. 记录失败、难例和缺失的证据时，保留选样条件和原文件引用，不复制媒体。
5. 记录每份输出用了哪些输入、处理方法、代码、配置和模型版本。
6. 保留逐样本结果、失败证据和复现信息。大文件按原路径和哈希引用，不只留汇总分数。
7. 收尾按[保存与清理分工](../LOCAL_ARTIFACTS.md#怎么瘦身)处理最后一次使用的缓存，不把缺账或重名当作删除依据。
