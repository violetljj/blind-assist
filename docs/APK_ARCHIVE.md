# APK 归档策略

BlindAssist 使用两层 APK 归档，服务于已明确的演示、老师查看、交付候选或里程碑；普通 debug 构建不自动归档：

- Git 里程碑收据：`releases/apk/` 只保留小型 Markdown/JSON 收据和本页的 SHA256 清单，不保留原始 APK。
- 完整外部归档：已确认需要留存的交付 APK 保存在 `E:\linnan\blind-assist-apk-archive\apks`。

完整本地归档创建于 2026-05-22，包含历史 APK 集合以及后续本地 debug 归档。归档清单位于：

```text
E:\linnan\blind-assist-apk-archive\APK_ARCHIVE_MANIFEST.csv
```

校验任意已归档 APK：

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath "E:\linnan\blind-assist-apk-archive\apks\<apk-name>"
```

## 留存一次交付

先按[交付检查](RELEASE_AND_VERIFICATION.md)确定实际交给对方的文件。下面以使用外置构建目录时的调试包为例。普通克隆把第一行改为 `$apk = 'app/build/outputs/apk/debug/app-debug.apk'`，演示包则选 `demo/app-demo.apk`。

```powershell
$apk = 'artifacts.local/work/gradle-build/app/outputs/apk/debug/app-debug.apk'
$original = Get-FileHash -LiteralPath $apk -Algorithm SHA256
$record = pwsh -NoProfile -File scripts/archive_apk.ps1 -ApkPath $apk | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or !$record.archivePath) { throw '归档失败，请查看脚本输出' }
$copy = Get-FileHash -LiteralPath $record.archivePath -Algorithm SHA256
if ($copy.Hash -ne $original.Hash) { throw '副本与原 APK 不一致' }
$record
```

[脚本](../scripts/archive_apk.ps1)会复制一份 APK 到外部目录，更新 CSV。它用源码里的版本号和固定的 `debug` 字样命名，不能靠文件名辨认实际包型。归档演示包时在交付记录中写明文件来源、包型和 SHA-256。

只有符合下方里程碑规则或用户明确要求时，才在上面归档命令后加 `-Milestone`（放在管道符前）。它另外往 `releases/apk/` 写一份 JSON，**不把 APK 放进 Git**。提交前对照 `(Get-Item -LiteralPath $apk).Length` 核对并补齐可能为空的 `size_bytes`。

## 历史 Git 里程碑 APK 迁移清单

以下 APK 已在 2026-07-19 逐文件 SHA256 核验并迁移为外部归档；本表和 `releases/apk/README.md` 保留可追溯的 Git 清单。

| APK | 大小 bytes | SHA256 |
| --- | ---: | --- |
| BlindAssist-v0.1.0-debug-958d5a9-rebuilt.apk | 32214207 | 00EE49D8142C8B35F19A36786F77BA348652684A7C2E7B602EDE3E766C3A09F7 |
| BlindAssist-v0.7.0-debug-d948f6b-rebuilt.apk | 32230591 | 8C97206267FB97CD5A56579A073553F9A96E94A0B289787B8F6277C4F94755ED |
| BlindAssist-v1.3.0-debug-e29b99a-rebuilt.apk | 32230591 | 26E9F01A326EBE90E3852C37F0FFD69D1B955BFCBFA74B4F6886FCC9B9D8998C |
| BlindAssist-v2.0.0-debug-52a0c93-rebuilt.apk | 32247033 | 769D19AEC89689C5CA566E685575F582A0C95CAE96F7009B616697A4402657A1 |
| BlindAssist-v2.6.0-debug-71f921d-current.apk | 32263443 | D937E7BDA2DC798847EB2BB4A1C67F573B12FA7338024D834B91064810899AB6 |
| BlindAssist-v3.2.0-debug-20260518-152635.apk | 46948985 | DA48B4C71BA2DE2F41F010F0ADBCC9E4B64CB2E31359B2E0D1B3327379A9CFC2 |
| BlindAssist-v4.1.0-debug-20260518-233751.apk | 47184730 | 6BB935CAB1FFC23A45FCAA003165DADB7E59A36456416E91A3891DAD977811E3 |
| BlindAssist-v4.8.0-debug-20260519-005155.apk | 47031020 | 0755CFA323BCD2BE0834850527DAF962A330B0AFE5259B0F44239CDDB0611F0D |
| BlindAssist-v5.3.0-debug-20260519-113731.apk | 47052096 | 263181516D3BFEECB4E00A6B5FE9310E282932E33EA981069B095ADEC8534D72 |
| BlindAssist-v5.8.0-debug-20260519-170622.apk | 47068480 | 290F8FAB30446C0E38024D766B7D7E63661BACCE4D9E869DE652CE79C0DEAF56 |
| BlindAssist-v6.9.0-debug-20260522-204908.apk | 47205843 | 8E29DB53AB6FA5E2AA257740E910027D96AA8F9A66501F4985535A3C788A862A |
| BlindAssist-v7.0.0-debug-20260523-000649.apk | 47205851 | E3D7F9DC265E1A173D26378AAC6D1C95429E303B245DFDBA206B95BD7063B9D5 |
| BlindAssist-v7.1.0-debug-20260524-162936.apk | 47205843 | 5ADA5DC82A71AABDA3438C76CA7E7AA9341C15FDD11308C2861E9695AD75F323 |
| BlindAssist-v7.6.0-debug-20260525-004833.apk | 47222231 | 2DE5CE894D0C46A8D099000B6E2624DA4B102E61A0E31BE8F501252D102520DC |
| BlindAssist-v8.1.0-debug-20260525-222724.apk | 47238663 | A48769A7A9F5233526DDD936AF40A6DB9321DBFD163E648D098D1F16576F94D8 |
| BlindAssist-v8.8.0-debug-20260612-140333.apk | 47288840 | 017CF063FFD651270335DDD3033E5018C64A86A8BD78351D2F4B9C1B16D23364 |
| BlindAssist-v9.4.0-debug-20260710-084153.apk | 47297084 | E4DB467B77F9628F04E4E2CF00AC8737C5FABE95ED60AC6EF6A8ED1518E067BC |
| BlindAssist-v9.9.0-debug-20260710-233951.apk | 55879856 | 53065A54A43ABF6256994CDC9E6C89F2F5680BE5BEA1FC9BDF88CAF26AA77BDD |

## 本地测试证据归档

历史 `test-artifacts/` 证据已复制到：

```text
E:\linnan\blind-assist-apk-archive\test-artifacts\test-artifacts-20260525-001501
```

该归档包含 145 个文件，总计 103,677,703 bytes。仓库后续不再跟踪新的 `test-artifacts/` 内容；未来设备回归证据应保留在 `artifacts.local/evidence/` 的分组目录中，或在用户明确要求时作为 release 附件处理。

## 后续规则

对需要留存的交付 APK，先完成外部归档并核验 SHA256。只有它是已记录的交付里程碑、当前 `versionName` 比已记录里程碑至少高 `0.5`，或用户明确要求记录 Git 里程碑时，才在 `releases/apk/` 提交收据。版本差值只是筛选条件，不能替代交付理由；普通 debug 构建无需进入完整外部归档。

新的测试截图、原始设备日志、临时 APK、zip 快照、PPT 导出、ONNX/PT/NPY 模型转换中间产物和机器本地缓存默认不进入 Git。`scripts/run_device_regression.ps1` 生成的设备回归证据写入 `artifacts.local/evidence/device-regression/<timestamp>/` 目录，只用于后续本地对比。CI 通过 `scripts/check_repo_hygiene.ps1` 执行这条面向未来的规则；既有 Git 历史不会因该策略被重写。
