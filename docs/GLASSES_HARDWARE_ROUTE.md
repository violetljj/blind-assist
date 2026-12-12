# 眼镜怎么接手机

**现在用两块板。** AtomS3R-M12 拍画面、测姿态，XIAO ESP32-S3 接 8×8 测距传感器。手机通过 Wi-Fi 分别收数据。这里的 H3 是 XIAO 上的固件，不是第三块板。

| 手上的设备 | 在 App 里从哪儿进 | 能做什么 |
| --- | --- | --- |
| Atom + XIAO，运行 H3 固件 | 首页 → [开始辅助](HARDWARE_OBSTACLE_DEMO.md#开始辅助) | 看画面，听基础测距提醒。画面不参与这项判断 |
| 同一套设备 | 首页 → [数据采集](PHONE_DATA_CAPTURE.md) | 检查三路输入，保存原始数据，导出 ZIP |
| 上述设备 + 兼容的手机和模型 | 首页 → [融合演示](HARDWARE_OBSTACLE_DEMO.md#融合演示) | 分别观察头部和身体前方的提醒 |
| 旧 XIAO，运行 `tof_wifi` | 首页 → 开始辅助 | 兼容旧版 UDP 测距和 [A+LOCAL 实验](HARDWARE_OBSTACLE_DEMO.md#旧固件与电脑中转)，不能录 H3 数据 |
| Atom + 单区 Unit ToF4M | 首页 → 旧版单区设备 | 读一个距离、检查视频，不能代替上面的 8×8 设备 |

## 第一次连接

1. **核对固件。** 相机板用 [atom_wifi](../research/active/hardware-bringup/firmware/atom_wifi/atom_wifi.ino)，测距板用 [tof_cnh_h3_wifi](../research/active/hardware-bringup/firmware/tof_cnh_h3_wifi/tof_cnh_h3_wifi.ino)。先前已配好这两块板就不用重刷。准备环境和编译方法见[实机接入说明](../research/active/hardware-bringup/README.md)。
2. **让两块板和手机在同一网络。** 可用可信的局域网，或让两块板加入手机的 2.4 GHz 热点。首次配网用电脑通过 USB 写入，App 不能刷固件或改 Wi-Fi 密码。之后两块板只需供电，无需电脑转发。
3. **检查设备是否真的在传数据。** 先关掉电脑预览和其他占用 H3 的程序。首页 → **数据采集 → 自动寻找设备**。看到相机画面、8×8 距离网格、姿态读数，且启用的输入都显示“已就绪”，才算接通。只找到地址不算。
4. **选一个页面使用。** H3 同时只接受一个 TCP 客户端。要换到基础辅助，先返回首页；要换到融合演示，在采集页点 **打开融合实验**。录制中请先停止并保存。

配网工具 [provision_wifi.py](../research/active/hardware-bringup/host/provision_wifi.py) 从本地私有 JSON 读取 `ssid` 和 `password`；Atom 通过 USB OTG 连接时加 `--usb-otg`。双网络固件可用单组配置配合 `--slot 1` 添加热点，不覆盖槽位 0 的局域网。切换时机见[热点说明](PHONE_DATA_CAPTURE.md#切换网络)。

**只连接获准使用的演示设备。** 局域网传输没有加密或设备身份认证。不要把密码、含密码的固件备份或原始画面提交到仓库。代人扫描、配对、发现设备、发控制命令、采集数据或刷写固件前，要取得明确授权。

## 找不到设备，先查哪一路

| 现象 | 核对项 |
| --- | --- |
| 两块板都找不到 | 检查供电、2.4 GHz 和所在网络。自动发现用 UDP 3334；广播受限时，在采集页展开 **连接与备注**，填两块板各自的局域网 IPv4 地址 |
| 找到 Atom，没有画面 | Atom 的画面来自 HTTP 81 的 `/stream`，不是手机相机。检查填的是不是相机板地址 |
| 有画面，没有姿态 | BMI270 姿态走 Atom 的 TCP 3336。旧相机固件也可能被发现，但不一定提供姿态 |
| 有画面，没有测距 | 查 XIAO 的供电、地址及 H3 占用情况。H3 用 **TCP 3335** 发送 64 区距离和回波直方图（CNH）；[旧固件](../research/active/hardware-bringup/WIRELESS_PROTOCOL.md)用的是 **UDP 3335**，端口号相同，数据不同 |

## 旧版单区设备

在“眼镜外设连接中心”点 **连接设备**。[连接代码](../core/device/src/main/java/com/linnan/blindassist/device/glasses/GlassesConnectionRepository.kt)检查 `/api/status`、`/api/range` 和 MJPEG 端点，识别 `atoms3r_m12_tof4m_` 固件。视频可用后点 **使用眼镜实时画面**。这不是蓝牙配对页。

[视频读取器](../core/device/src/main/java/com/linnan/blindassist/camera/AtomS3rMjpegFrameSource.kt)只保留最新的完整 JPEG。图像进入与手机相机相同的检测和提醒流程。单区 ToF 的距离、有效性和时间随帧保存，不参与风险判断。设备时间未映射到手机时钟（`EXTERNAL_DEVICE_MONOTONIC_UNMAPPED`），不能直接相减来算延迟。

## 查实现和历史资料

- [当前实机进展](../research/active/hardware-bringup/CURRENT.md) · [数据格式](../research/active/hardware-bringup/PROTOCOL.md) · [网络安全边界](THREAT_MODEL.md)
- 追溯旧工程时，工作区的 `glassses`、`esp32参考资料` 只是参考入口。先看 `services/` 下的 `audio_service.py`、`camera_service.py`、`microphone_service.py` 和 `stm32code/` 下的 `esp32_firmware_mic.ino`、`speaker.cpp`。不要用不完整的 `glassses-main.zip`、失败克隆或临时恢复目录代替源码。
- 旧 TCP 音频和视频协议不能直接用于新设备。扩展控制命令时先处理权限、超时、重复发送和断线；没有外设时，App 仍应能正常打开并说明哪些功能不可用。
