# AIM Jetson 接收与解算 App v0.3.0

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

Jetson本地仪表盘加常驻后台服务。CAM2继续运行冻结的「AIM 高光并行」App，Jetson通过USB网卡接收AIMO v1，计算高光视线角α，配对控制板槽角β，再生成沿槽位置和速度候选。服务不发送使能、运动、失能、零位或参数写入命令。

目前只完成PC/WSL离线验证和打包，Jetson不在线，未做ARM64板端运行、USB接入、时序或600秒实测。

## 离线启动

运行依赖为Python 3.10及以上的标准库。无需安装NumPy、OpenCV、CUDA、Qt或在线下载前端资源。镜头反畸变使用标量Brown模型，已与冻结历史样本及现有OpenCV实现作数值对照。

```sh
python3 app.py --verify
python3 -m unittest discover -s tests -v
python3 app.py --demo
```

Windows可用`python`替换`python3`，或双击`run-demo.cmd`。演示只在127.0.0.1模拟相机和槽角，不连接CAM2、Jetson或电机。模拟输出带`simulated=true`，真实消费有效位强制为false。

默认界面为`http://127.0.0.1:18800/`。支持启动/停止接收、参考连续性确认与撤销、α/β/位置/速度/年龄显示、近期轨迹和统计。正常运行无限时；`--seconds 60`可限定运行时长，`--no-browser`用于后台服务。

## Jetson部署

1. 解压整个目录到Jetson用户可长期保留的位置。
2. 运行`python3 app.py --verify`，核对原包哈希与冻结5帧回放。
3. 编辑`settings.json`设置USB相机地址和槽角输入；编辑相应`configs/*.json`更新标定参数。修改工厂文件后原清单哈希会发生变化，需自行记录新配置版本，不应把校验失败当作原包仍一致。
4. 运行`python3 install.py`生成当前用户的桌面入口与systemd用户单元。安装器不自动启动、不自动使能服务，不改网络、内核、功耗或CPU亲和性。
5. 桌面打开「AIM Jetson 接收与解算」，或运行`python3 app.py --no-browser`。

如需后台自启，可在安装后显式执行：

```sh
systemctl --user daemon-reload
systemctl --user enable --now aim-jetson.service
```

桌面实例和后台服务共用18800端口，二者择一运行。用户服务的登录/退出存活策略沿用本机systemd设置，本安装器不修改linger。

记录的目标环境为Orin Nano Super、JetPack 7.2.1、Jetson Linux 39.2.1、Ubuntu 24.04.4 LTS，来源为用户报告，尚未板端核验。本包不依赖JetPack特定API，也不据这些版本号推断驱动兼容性。

## USB观测与槽角输入

CAM2为TCP服务端，默认`10.6.100.1:18766`，Jetson为客户端。USB网卡需由现场网络配置提供到该地址的路由；App不改网卡地址。CAM2开始采集后，接收器自动握手、ACK、每0.2秒交换时钟并在断线后重连。

`settings.json`中`controller.mode`默认`disabled`：仍可接收视觉并计算α，但不会假设滑槽水平或伪造槽角，因此不会产生可消费的联合位置。

| 模式 | 配置 | 用途 |
|---|---|---|
| `disabled` | 无额外配置 | 只接视觉角，不连接控制板 |
| `jsonl` | `path`为槽角JSONL文件 | 控制程序拥有串口时，由它提供同机时间戳的只读快照 |
| `serial` | `path`为实际`/dev/serial/by-id/...` | App独占串口，仅发送字面查询`status\r`，目标60 Hz |

串口不能同时由RL控制进程和本App占用。如果控制进程已经持有控制板USB串口，使用JSONL快照。串口原生实现为Linux termios，不依赖pyserial；实际轮询率仍需板端测量，60 Hz只是目标。

JSONL每行示例：

```json
{"pc_receive_ns":123456789000,"angle_rad":-0.037,"enabled":true,"feedback_ok":true,"fault":0,"source_epoch":"controller-boot-001"}
```

`pc_receive_ns`必须来自**该Jetson**的`time.monotonic_ns()`，记录收到控制板状态的时刻；不能直接复制Windows、MCU或另一台机器的时间戳。`source_epoch`应在控制器复位或零位周期改变时变化；文件替换、截断或时间戳回退也使参考失效。文件由输入方轮转，读者限制历史量。

每次启动及槽角会话变化后，人工确认实际水平参考连续，再点“确认当前水平参考连续”。该按钮只确认软件参考，不发送电机指令，也不把当前杆角重新设为0。默认沿用`theta=-(q+0.037)`、`beta=theta+pi/2`。串口状态未提供可验证的固件启动计数，无法保证发现所有未导致断连的复位；已知复位后须主动撤销参考并重新确认。

## 输出给RL

`GET /api/latest`返回`aim-jetson-result-v1`。如在配置中启用`output.enabled`，后台发布线程向`127.0.0.1:18768`发送同一JSON结构的UDP包。每帧唤醒，未有新帧时约10 Hz发送状态心跳；通知合并，不排队积压旧结果。

| 字段 | 口径 |
|---|---|
| `session_id, frame_id` | 观测唯一标识；心跳重复帧不代表新观测 |
| `camera_read_ns, device_clock` | CAM2读帧返回时刻及设备时钟域 |
| `host_receive_ns, host_position_ready_ns, host_publish_ns` | Jetson单调时钟，接收、解算就绪与本次发布时刻 |
| `estimated_age_ms` | 当前观测年龄上下界；未经跨时钟交换则为空 |
| `pixel, alpha_deg` | 原图高光像素、有符号视线角候选；原图ROI原点已由CAM2恢复 |
| `theta_rad, beta_rad, controller_angle_rad` | 已配对槽角，内部弧度 |
| `candidate_position_mm` | 远离转轴的外端面为0，朝转轴为正的名义位置 |
| `velocity_candidate_mm_s` | 相对滑槽的有符号速度候选，朝转轴为正，mm/s |
| `velocity_candidate_available, velocity_candidate_usable` | 分别表示拟合就绪、当前数据通过消费门限；不代表物理精度通过 |
| `velocity_timestamp_ns, velocity_clock_id` | 速度所属的当前CAM2读帧返回时刻与时钟域 |
| `candidate_available` | 数学候选存在，不代表新鲜、锁定、合格或可控 |
| `position_candidate_usable` | 实际数据、当前锁定关联、未预测、连接有效、时效及参考通过、结构范围内 |
| `metric_valid, ball_center_valid, exposure_timestamp_valid` | 当前均为false，不能把候选当作已验收绝对球心位置 |
| `simulated` | 演示数据必为true；真实消费端应拒绝 |

视觉年龄默认100ms，槽角年龄上界250ms，时钟偏移区间宽度最多50ms。配对使用映射读帧区间之前的最近过去槽角，不插值或外推。默认只对结构范围0..200mm作诊断门限，7..193mm仍为CAD名义球心端点，尚非实测有效行程。资格与物理标定口径见[API说明](API.md)。

## 速度输出

速度为`dx/dt`，x是已经考虑当前槽角的沿槽坐标，不是世界惯性速度。获得两个真实有效点即输出差分，`velocity_quality=preliminary`；积累5个真实点后，改为因果二次拟合的当前时刻导数，`velocity_quality=fitted`。同时保留`velocity_raw_mm_s`供诊断。时间差来自CAM2读帧返回时刻，未使用USB到达间隔；它仍不是曝光时刻。

30 FPS下，初步速度约33ms后就绪，约133ms后切换5点拟合；60 FPS下对应约17ms和67ms。差分是两次观测间的平均速度，代表时刻为区间中点；`velocity_effective_timestamp_ns`记录该中点，拟合时则为当前帧。观测窗跨度不是固定输出延迟，但一般运动仍有窗口带来的频率响应误差。没有未来帧、目标点状态机、强制静止或过零死区。

短缺测最多保留2帧，仅保留真实测量，恢复后按实际不规则时间间隔继续拟合，无需再积累5点。保留历史的间隔上限150ms，为30 FPS丢2帧后的约100ms恢复间隔留出抖动余量。第三次连续缺测、间隔超限、非视觉缺测引起的位置无效、时效/槽角异常或会话/观测源/参考周期变化仍会清窗。小于1ms的时间间隔拒绝求导；重复帧不增加样本或消耗缺测预算。

缺测期间可单独给出`velocity_predicted_mm_s`，采用最近速度的恒速保持假设，默认最多100ms。预测不会写入测量窗口，`velocity_candidate_usable`仍为false。下游若允许预测，须单独检查`velocity_prediction_usable`、源时刻与年龄上界；心跳会重新核对预测是否超龄。无新报文时不伪造帧或时间戳，断线/停止后预测不可用。

参数在`settings.json`的`velocity`中：`window_size=5`、`min_samples=5`（拟合切换阈值）、`max_gap_ms=150`、`min_dt_ms=1`、`max_missing_frames=2`、`prediction_horizon_ms=100`。物理速度上限尚未标定，未编造速度限幅；错误定位仍可能导致速度尖峰。高光/几何的状态相关偏差也会进入导数，因此`velocity_metric_valid=false`。实机速度精度和附加耗时仍待验证。

## 资源与停止

接收/轻量解算在同一接收线程中于ACK后执行；槽角读取、UDP发布、轮转日志和HTTP界面各有独立所有者。图表仅保留600帧历史，槽角最多4096条且约5秒历史，日志队列256条、默认8个8MiB文件。界面5 Hz刷新，不作为RL的30 Hz消费入口。

日志上限是**每次运行**64MiB；反复启停产生的历史运行目录会保留供审核，不自动删除。JSONL输入文件的增长由输入方管理。Ctrl+C、SIGTERM或界面停止均会关闭接收连接、日志线程和只读串口；停止接收不会替代下游控制器的失能流程。

## 尚不能确定、不能肯定或不能推断

- 未在Jetson实机测吞吐、延迟、调度长尾、USB网络与原生串口；PC和WSL通过不等于ARM64部署验收。
- 原始高光到球心、有效光心、灯位和当前焦点/成像模式仍未精确资格确认。没有加入本轮端点常量补偿或22.17mm机械参考灯位。
- SDK读帧返回不是曝光时间戳；双向时钟交换为短期偏移区间估计，不是硬件同步或精确单程传输延迟。
- 速度为沿槽位置候选的因果导数，缺测速度预测是另列的恒速假设；不输出加速度、位置预测或RL控制动作，未完成速度物理精度验收。
- 系统级实时优先级、绑核、Jetson功耗模式和CUDA迁移未设置，需设备上线后基于测量再决定。
