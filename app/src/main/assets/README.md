# 主应用随包文件

正常克隆已经包含 `yolo11n_fp16_320.tflite` 和类别表 `coco_labels.txt`，无需另行下载或覆盖。要核对这两个文件，从仓库根目录运行：

```powershell
pwsh -NoProfile -File scripts/check_open_source_readiness.ps1
```

大小和 SHA-256 见[公开文件清单](../../../../config/public_release_assets.json)，模型来源、许可和使用限制见[模型卡](../../../../docs/MODEL_CARD.md)。

**要安装融合演示的模型？不要放在这里。** 按[部署步骤](../../../../docs/HARDWARE_OBSTACLE_DEMO.md#安装融合模型)写入手机。`hardware_local/` 里是旧版 A+LOCAL 的文件；当前 H3 固件下，“开始辅助”用的是基础测距。
