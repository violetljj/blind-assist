# EgoClear：实验记录与手机回放

[当前结论](CURRENT.md) · [演示应用](../../../apps/demos/egoclear-demo-app/) · [真机测试模块](../../../apps/canaries/egoclear-device-canary/) · [逐次运行记录](RUNS.md)

EgoClear 根据连续画面和相机姿态判断前方是否有障碍，不接眼镜上的 ToF。想查“模型有没有及时报”，看第 20 阶段；想查“手机能跑多快”，看第 19 阶段；手里有 `.egoclear` 文件，直接看[回放步骤](#回放手机录制的片段)。

## 怎么读第 20 阶段的数字？

[实验报告](PHASE20_FRESH_UNSEEN_BLIND_PROBE_20261122.md) · [数据筛选与推理](phase20_fresh_unseen_blind_probe_l4.py) · [计分代码](eval_closed_loop.py)

这批数据用于探索（`EXPLORE`），排除了当时已用的片段和 SANPO 官方测试样本。看过结果后，同一批录像不能再当作全新测试。以下字段都来自本地结果 `artifacts.local/work/egoclear-v0-phase20/phase20_fresh_blind_results.json`，不随仓库分发。

| 常见问题 | 看什么 |
| --- | --- |
| 54.7% 是识别率吗？ | 不是。`frozen_thr050_audits` 里，`late / avoidable` 是模拟可避事件中迟报或没报的比例，越低越好。每个片段模拟 6 组步速和反应时间。`fa_fr_km` 统计每公里的误报帧数，`fa_ep_km` 统计每公里的误报段数。 |
| 为什么同一组头戴录像还有 59.8%？ | `thr=0.50` 固定阈值，得 64/117。`@120` 则从候选阈值中挑每公里误报不超过 120.3 帧且迟报或漏报最少的一档。`evals.v14.fresh_sanpo_real_unseen.modes.raw` 这组候选**不含 0.50**，选到 0.52，得到 70/117。 |
| 变暗后也是 59.8%，能说明夜间表现吗？ | 不能。这里只把同一批图像亮度乘以 0.18，而且重新选到的阈值是 0.32。`fresh_sanpo_real_dark018` 不是夜间实拍。 |
| 异常画面的 12/12 是什么？ | 4 组数据各模拟黑屏、手指遮挡、全白 3 种情况。`omni_audits` 只看 4.1 米档的不确定度是否大于 0.65；[手机引擎](../../../apps/canaries/egoclear-device-canary/src/main/java/com/linnan/blindassist/egoclear/EgoClearStreamingEngine.kt)要求 1.3 至 4.1 米之间每一档都达到 0.96，才按这条规则标为 `UNKNOWN`。两者不能直接换算。 |
| 能看出下台阶检出率吗？ | 不能。`omni_gt_stats` 中 4 组的 `drop_pos_frames` 都是 0。平地误报率不能代替落差检出率。 |

## 回放手机录制的片段

1. 在装有模型的手机上打开独立演示，等加载结束，核对“模型”按钮显示的版本。应用会优先找 v14，缺文件时可能加载旧版。点“录回放”，等“已保存离线回放”提示，记下文件名。完整一段为 50 帧。录制和保存逻辑见 [EgoClearDemoActivity](../../../apps/demos/egoclear-demo-app/src/main/java/com/linnan/blindassist/egoclear/demo/EgoClearDemoActivity.kt)。
2. 从应用外部目录 `Android/data/com.linnan.blindassist.egoclear.demo/files/replays/` 取回对应的 `.egoclear` 文件。它包含画面和姿态，存到 `artifacts.local/work/` 下的新目录，不提交到 Git。
3. 在仓库根目录用 PowerShell 7 运行下面的例子。示例用本地已有的 **5 帧**检查片段；换成自己的文件时改 `$clip`。需要 Python 3.11+ 读取 `config/local.toml`，其中的 `research_python` 指向装有 NumPy 和 ONNX Runtime 的环境。模型文件取自[第 19 阶段](PHASE19_V14_HYPER_OMNI_20261122.md)，不是手机用的 DLC。

```powershell
$py = python -B -c "import pathlib,tomllib; print(tomllib.loads(pathlib.Path('config/local.toml').read_text(encoding='utf-8-sig'))['research_python'])"
$clip = 'artifacts.local/work/egoclear-v0-phase16/smoke_user_room.egoclear'
$models = 'artifacts.local/work/egoclear-v0-phase19'
& $py -B research/active/egoclear-v0/replay_handheld_audit.py `
  --replay $clip --thr 0.50 `
  --model "v14=$models/egoclear_v14_encoder_fp32.onnx:$models/egoclear_v14_step_fp32.onnx"
```

[回放脚本](replay_handheld_audit.py)在电脑 CPU 上运行。每组 `--model` 输出一行 JSON，先核对 `model` 和 `frames`。例如 `alert_rate_1.9m@thr = 1.0` 表示每帧的 1.9 米档分数都达到阈值，**不表示每次都报对了**。脚本不读取障碍标签，也不复现整套手机提醒逻辑。可重复传入 `--model` 比较多个模型；两份 ONNX 路径用冒号分隔，在 Windows 下用相对路径，避免盘符冲突。

## 追溯模型与部署

| 想核对什么 | 入口 |
| --- | --- |
| v14 如何组合旧模型、两种精度在手机上差多少 | [第 19 阶段](PHASE19_V14_HYPER_OMNI_20261122.md) · [模型定义](egoclear_v14_model.py) · [训练与导出](phase19_train_v14_hyper_omni_g4.py) |
| 如何减少编码耗时、避免遮挡时继续沿用旧判断 | [第 17 阶段：v12](PHASE17_V12_TURBO_OMNI_20261122.md) · [第 18 阶段：v13](PHASE18_V13_APEX_OMNI_20261122.md) |
| 六通道输出、旧版对照和最早的手机验证 | [第 16 阶段：v11](PHASE16_V11_OMNI_BLINDASSIST_20261122.md) · [第 10 阶段：Android](PHASE10_ANDROID_CANARY_20261121.md) |

第 0–20 阶段文件保持原路径，以便复用报告中的命令。新一组实验另建子目录，模型、录像和结果放在忽略的 `artifacts.local/work/egoclear-v0*/`。整理前的入口见 Git `064d3435`。
