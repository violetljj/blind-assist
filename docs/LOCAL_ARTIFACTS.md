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

**按实际能否恢复来处理，不按目录名或扩展名猜。** 同一批整理只需一份清单，已有授权不用重复确认。

- 只想找东西或节省空间：先查清单。已授权范围内，可直接补索引、整理入口，或对闲置文件原位无损压缩并复核内容。不为分类改动原路径。
- 要去掉副本或缓存：确认归属、引用、占用和重解析点。已有清理授权且能从保留材料恢复的，按批处理，记录路径、字节数、校验值和恢复办法。用解包文件代替传输包时，先重组整包并核对 SHA-256。同名、同大小或一个可访问的网址都不够。
- 唯一原件、模型、失败记录、评测证据、仍在使用的文件和其他项目资料默认保留。移走或不可逆删除须有相应明确授权。不能确定的条目先跳过，不阻塞其他项。历史清理记录不是下一批的授权。

旧数据不见了，先查本机 `artifacts.local/cleanup-records/` 和对应任务的 `evidence/` 回执。以最近一次实际校验为准；旧清单的逻辑字节数不等于现在的物理占用。

## 联接和构建出问题时

主力机应显示 `Junction` → `F:\ba-data\blindassist-artifacts-20260805`。报告容量时给出逻辑入口、物理盘和 F 盘可用空间。目标不符只停有关写入，核实后再恢复。副机按[副机说明](operations/WORKER_HANDOFF.md)使用自己的数据盘。

- 外层 CARLA 入口指向 `artifacts.local/runtime/carla-asset-library/`；外层产物和临时入口分别指向 `legacy/outer-workspace-artifacts/` 和 `tmp/outer-workspace/`。登记过的 worktree 用独立联接指向 `artifacts.local/worktrees/<worktree>/`。调整后运行 `pwsh -NoProfile -File scripts/check_repo_hygiene.ps1`。
- JDK、SDK 等共享工具在 `E:\codex-tools\projects\blindassist\`。模块 `.cxx/` 是机器绑定的构建缓存，不提交，也不顺手清空。根目录不能留 native 编译产物；确需迁移时保留原路径、长度和 SHA-256。
- [旧入口完整映射与 7 月清理记录](https://github.com/violetljj/blind-assist/blob/0ae97d147a65efa64a6e9c8d390ec9d60720c297/docs/LOCAL_ARTIFACTS.md)仅供追溯。
