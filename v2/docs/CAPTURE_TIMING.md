# OV2640 模块与采集时间接口

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

## 已知硬件和信号方向

用户提供的两排丝印，按各排从上到下对应：

| 第一排 | 第二排 |
|---|---|
| PWDN | FLASH |
| PCLK | D7 |
| D6 | D5 |
| D4 | D3 |
| D2 | D1 |
| D0 | RES |
| SDA | HERF |
| SCL | SYNC |
| GND | 3V3 |

XCLK 由模块上的 24 MHz 晶振提供，FPGA 无法读取/驱动。这里的 24 MHz **不是 FPGA 时间戳计数频率**，也不直接决定 PCLK 或帧率。

按 OV2640 常规视频工作模式：D0～D7、PCLK、HREF、VSYNC 为相机输出，接到 FPGA 输入；丝印 HERF/SYNC 暂按 HREF/VSYNC 解释，需要板级原理图最终确认。SCL 是 FPGA 发出的配置时钟，SDA 是 SCCB 双向数据；RES 对应复位、PWDN 对应休眠控制。FLASH 的板级连接尚未确认，不当作曝光触发输入。

“模块有引出引脚”不代表“由外部驱动全部引脚”。目前没有具体寄存器/接线证据支持此前假设的外部同步从模式，因此软件采用相机连续输出、FPGA记录实际帧事件的接入约定。不要直接将相机正常输出的 PCLK/HREF/VSYNC 当成 FPGA 驱动信号。

传感器引脚依据：[OV2640 V2.2 数据手册第7–8页](https://dl.espressif.com/dl/schematics/Camera_OV2640.pdf)。曝光按行且受模式/时钟影响，见 [Arducam 曝光说明](https://www.arducam.com/blog/manual-exposure-ov2640/)。该说明中的 UXGA 时序不能直接代入当前800×600。

## 本版已实现的范围

现阶段仍使用视频模拟解码后的图像输入，可另带 FPGA 格式时间戳 CSV。没有实现物理 FPGA 链路、RGB565 传输协议或 Jetson 零拷贝。

默认视频输入沿用 PTS；异常 PTS 出现后切换为连续的 FPS 合成时间，之后不跳回其他时基。视频时间不视为真实曝光时间。显式传入硬件时间文件后，完全使用该文件驱动运动状态，不因错误或缺行回退到 FPS。

```powershell
# 项目根目录运行；原有默认示例依然可用
.\run-v2.ps1

# 合成时间戳示例：含抖动和32个缺失帧号，画面明确标记SYNTHETIC
.\run-v2.ps1 -InputVideo '.\v2\assets\timing-jitter.mp4' `
  -TimestampCsv '.\v2\assets\timing-jitter.csv' `
  -TimingProfile '.\v2\configs\timing-synthetic-30fps.json' `
  -OutputDir '.\v2\results\timing-demo'

# 图像与采集记录一一对应的硬件时间回放
.\run-v2.ps1 -InputVideo 'D:\capture\frames.mp4' `
  -TimestampCsv 'D:\capture\timestamps.csv' `
  -TimingProfile '.\v2\configs\timing-ov2640-example.json' `
  -OutputDir '.\v2\results\hardware-time-replay'
```

原生程序参数为 `--timestamps CSV --timing-profile JSON`，必须成对提供。镜头/平面参数继续使用独立的 `--kinematics`；时间标定与几何标定不互相替代。

## FPGA 时间记录约定

CSV 为 UTF-8 无 BOM，固定表头，无空白行和额外列：

```csv
frame_index,frame_id,timestamp_ticks
0,1200,10000000000
1,1201,10003333333
2,1203,10010000000
```

- `frame_index`：当前视频内的零起始帧序号，必须连续。一行对应一张解码后图像，不能插入没有图像的占位行。
- `frame_id`：采集源的帧序号，无符号64位，严格递增。在相机帧边沿计数，而不是在PC收到图像时计数。上例缺失1202，软件记录丢帧1次。
- `timestamp_ticks`：所选帧事件处锁存的无符号64位计数，严格递增。接收图像前后不得重新生成时间戳。
- 短计数器须先扩展/解回绕为64位。程序拒绝倒退、重复、溢出、帧图像数量不符和超过1秒的相邻时间间隔；不会静默猜测回绕或继续输出成功摘要。

硬件计数先以整数相减，再转换秒，因此首次计数超过2^53也不会先丢失低位。`time_s` 是相对首次帧事件的运行时间，不是UTC。计数器频率误差、输入事件锁存误差仍需硬件实测，位宽和计数分辨率不代表曝光准确度。

FPGA 用 PCLK 接收像素、处理同步信号跨时钟域、记录时基事件，然后将图像及其原始帧号/计数一起传出。具体 CDC 和缓冲实现不属于本轮PC代码。

## 时间配置与曝光映射

`timing-ov2640-example.json` 中100 MHz计数器、30 FPS和VSYNC上升沿**全部为接口示例值**，必须按FPGA实际计数器和选取边沿修改。VSYNC极性不自动探测。

```json
{
  "format_version": 1,
  "profile_id": "my-fpga-timing",
  "tick_hz": 100000000.0,
  "nominal_fps": 30.0,
  "event": "vsync_rising",
  "exposure_mapping_status": "unknown",
  "synthetic_only": 0
}
```

`event` 支持 `vsync_rising`、`vsync_falling`、`first_href`。状态 unknown 时，没有曝光映射，即使文件里放了示例偏移数字也不会应用。当前运动模型按帧事件时间计算，曝光时间偏差尚未计入位置协方差。

经过真实时序/光学标定后，可声明 `exposure_mapping_status: "calibrated"` 并提供：

- `exposure_start_offset_us`：从所选事件到指定原图参考行曝光开始的有符号偏移，单位微秒，允许为负。
- `exposure_us`：固定曝光时长，单位微秒，必须大于零。
- `reference_raw_row`：该映射对应的原始图像行号，零起始。

程序采用 `time_s = event_relative_s + exposure_start_offset_us*1e-6 + exposure_us*0.5e-6`。首次时间可以为负。`exposure_time_valid=1` 只表示按配置声明建立了该参考行的映射，不是软件证明了硬件标定可靠；合成测试另外标记 `timestamp_synthetic=1`。

本版只支持整段固定曝光偏移，不支持逐帧变曝光或不同目标行的时间补偿。即使有参考行映射，也没有校正圆弧各点的滚动快门形变，`rolling_shutter_corrected` 始终为0。参考行映射不能宣称等于运动球心每帧的真实曝光时间。更改传感器工作模式、裁剪、时钟/blanking或曝光后需要重新验证映射。

## 运动学和下一帧预测

滤波器使用相邻硬件计数差除以 `tick_hz` 得到实际dt。丢帧时按更长dt传播状态与协方差，不把缺帧压缩成一个正常周期。

下一帧预测使用 `1/nominal_fps` 作为前瞻周期；它是名义时刻预测，不提前读取后续CSV行，也不保证下一帧真实到达时刻。视频分支使用视频FPS。CSV提供 `prediction_horizon_s` 和 `prediction_time_s`，消费端应一并读取。标注视频依然按固定FPS编码，抖动和缺帧间隔应以CSV为准。

输出新增 `frame_id`、`timestamp_ticks`、`event_relative_s`、`dt_s`、`dropped_before`、`timestamp_source`、`time_reference`、`exposure_time_valid`、`timestamp_synthetic`、`prediction_horizon_s`。硬件原始计数在CSV中按完整十进制整数输出；分析工具读取时不要先转成float。

每次成功运行保存 `timing_model.json`；指定时间配置时另保存 `timing_profile_used.json`。`summary.json`包含时间模型和总缺失帧数。`model_state_valid`表示滤波状态条件通过，不等同于曝光时基或真实物理参数已验证。

## 验证

```powershell
# 设置CUDA OpenCV DLL搜索路径后
ctest --test-dir v2/build -C Release --output-on-failure
python v2/tools/test_timing_replay.py --output v2/results/timing-tests
```

回放测试依赖已有Python工具链的numpy与imageio-ffmpeg，不依赖Python OpenCV。测试包含超过2^53的计数、丢帧、帧间抖动、异常数据拒绝、固定曝光偏移、时间尺度改变，以及仍按视频FPS计算的对照。全部为合成图像/时间，不代表真实OV2640曝光标定或采集精度。
