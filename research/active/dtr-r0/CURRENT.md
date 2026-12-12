# DTR：相机和测距传感器一起用，提醒就更准吗？

**保留研究结果，不改 App。** 2026-10-11 的实验发现，在中距离上，融合模型比单用相机找到了更多有障碍的区域，但按事先选好的阈值判断，误报也更多。项目现在做什么，见[研究决定](../../../docs/CURRENT_DECISION.md)和[实机进展](../hardware-bringup/CURRENT.md)。

## 为什么融合实验通过了，还是没用在手机上？

[融合 v4](nearfield/SYNC_FUSION_CONFIRM_V4_DEV_20261011.md)用了 16 组此前没用过的录像。相机画面是真的，测距数据则是用原始深度加扰动模拟的。每次判断的是一小块区域有没有障碍，不是一个人能否及时收到提醒。

在 0.8–1.5 米范围，实验先问：允许的误报比例在 0 到 5% 之间时，谁更善于把有障碍的区域排在前面？综合这段区间，融合模型 D′ 比单用相机和直接取两者较高分都好。但按固定阈值判断，结果是：

| 方法 | 有障碍时判对（共 2,873 次） | 采样范围内无障碍却报了（共 866 次） |
| --- | ---: | ---: |
| 只用相机 | 1,810 | 38 |
| 只用模拟测距 | 1,899 | 57 |
| 取两者较高分 | 2,178 | 26 |
| 融合模型 D′ | 2,538 | 48 |

另有 869 次无法判断（`UNKNOWN`），不算无障碍。近距离没有确认排序优势，远距离只做了描述。[独立测距参考覆盖不足](nearfield/SYNC_RGB_TOF_DATASET_V1_1_DEV_20261011.md)，不能从表里推算实机误报率。

[上一轮 v3](nearfield/SYNC_FUSION_CONFIRM_V3_DEV_20261011.md)没通过：比单用相机多命中 87/2,077 次，但收益的置信区间包含零。v4 沿用模型，依据 [v3 事后分析](nearfield/SYNC_FUSION_V3_MATCHED_FREE_POSTHOC_DEV_20261011.md)提出新问题，再用新数据检验。v4 通过不改变 v3 的结论。

## 当时保留了什么？

- **近处用 ToF 测距，0.8 米及以上用 DAV2 估计深度。** [单看相机画面](nearfield/RGB_BAND_HYBRID_DEV_20261010.md)，159 个有近处障碍的区域里，DAV2 找对了 1 个，UniDepth 找对了 48 个。但 UniDepth 在 694 个空区域中误报 29 个（4.18%），超过预设的 2% 上限，所以没换。[另一轮校准](nearfield/RGB_MATCHED_FREE_ARKIT_CAL_DEV_20261010.md)按原规则停在第一阶段。
- **模拟中保留强提醒，另加轻提醒。** [早期成本比较](nearfield/CNH_S_ENSEMBLE_CONFIRM_DEV_20261010.md)有两项未过。后来[改为比较提醒得失](nearfield/CNH_S_ENSEMBLE_TRADEOFF_DEV_20261010.md)：1,024 个模拟接触事件中多了 185 个及时提醒，代价是 1,536 段远离障碍或无障碍的片段里，收到提醒的从 112 段增至 155 段。
- **模拟有效，不等于实机有效。** [重训](nearfield/CNH_NO_BIN0_DR_RETRAIN_DEV_20261011.md)后又[修复背景扣除](../hardware-bringup/LOCAL_SIGNED_BIAS_CONTRACT_DEV_20261011.md)，无回波的人工输入不再触发。但宿舍三段“空通道”回放中，头部区域仍有 381/381 个窗口触发强提醒。尽头约 3 米还有幕布，不能把它们都算成误报。当时缺的是尽头超过 4.5 米的空走廊和墙、细杆对照。

## 复查旧实验

[模拟默认配置](nearfield/CNH_SIM_DEFAULT_CANDIDATE.json)是去掉首个距离格、随机模拟仪器差异的新 S 模型配合 LOCAL v4；[加载程序](../hardware-bringup/host/local_signed_bias_default.py)核对版本。保留 M3、原 5 格、A+LOCAL 和 L2。旧动态路线 R2 仅留档。本轮未动保护集 `480/test`，不根据已看过的结果重调阈值。

[阶段总结](STAGE_SUMMARY_20261011.md) · [运行记录](RUNS.md) · [更早的 DTR 研究](README.md)。整理前全文见 Git `064d3435`，v3 整合前见 `95f451e6`。复现时可查 v3 协议 `ec252d68`、v4 协议 `270abc0a`、旧 S 权重 `6e441f9a` 和重训版 `193e4a21`。旧实验的失败和停止条件仍以各自报告为准。

当时的路线状态：`ALGORITHM_EXPLORATION / M3_RETAINED / HARDWARE_DEFERRED`。
