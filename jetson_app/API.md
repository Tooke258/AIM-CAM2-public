# Jetson App v0.3 接口和几何口径

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

CAM2线协议复用`vendor/glint_result_protocol.py`，AIMO v1、96字节FRAME、CRC32、大端序。相机TCP端口18766；本地仪表盘18800；可选本地UDP结果18768。没有新的CAM2固件或协议改动。

## 几何与资格

配置完整复制自冻结工程。当前槽长200mm、球径10mm、镜头轴到转轴横距120mm、远端外侧面到轴219mm、槽底高于轴1.7mm、端壁2mm。先反解Brown畸变求高光射线，再按`theta=-(q+0.037)`和`beta=theta+pi/2`作球心约束线求交。

`math_core.py`只作等价标量数学移植，避免部署图像处理库；不新增标定数据，不采用表观球径测距，不启用光源偏置或端点拟合。50次/1e-12像素终止策略与既有Brown反解对应；实际数值等价性由`validation/`中的离线对照记录说明，不能解释成物理精度。

当前`alpha_deg`是高光角，毫米位置是粗模型候选，`metric_valid=false`和`ball_center_valid=false`固定保留。`position_candidate_usable=true`只表明候选通过当前数据关联、时效、参考和结构门限；下游若要求已完成绝对标定的数据，必须同时检查物理资格位。

## 本地HTTP

| 方法/路径 | 返回 |
|---|---|
| `GET /health` | 版本、进程状态、是否模拟 |
| `GET /api/latest` | 当前结果；每次读取更新年龄与可用性 |
| `GET /api/status` | 当前结果、统计、日志和输入健康、最多600帧图表数据 |
| `POST /api/action` | 仅`start/stop/confirm_reference/revoke_reference`，由本地页面携带令牌 |

HTTP仅绑定127.0.0.1。页面操作没有电机指令入口；停止只关闭本接收服务，不改变控制板使能状态。

## 观测速度字段（v0.2引入，v0.3扩展）

结果schema仍为`aim-jetson-result-v1`，向后兼容地增加以下字段。CAM2线协议未改变。

| 字段 | 定义 |
|---|---|
| `velocity_candidate_mm_s` | 两点初步差分或完整窗因果二次拟合导数，沿槽朝转轴为正，mm/s；未就绪为null |
| `velocity_raw_mm_s` | 连续有效位置的两帧差分，诊断用，不作为滤波输出 |
| `velocity_candidate_available` | 历史样本及拟合条件满足，数值存在 |
| `velocity_candidate_usable` | 当前真实位置候选有效、参考一致且速度就绪；停止、断线、超龄后为false |
| `demonstration_velocity_usable` | 仅模拟演示使用，真实消费端拒绝simulated数据 |
| `velocity_timestamp_ns, velocity_clock_id` | 产生本次输出的当前帧CAM2 read-return时刻/时钟域 |
| `velocity_quality` | `preliminary`为两点差分；`fitted`为完整窗二次拟合；`unavailable`为无当前速度 |
| `velocity_effective_timestamp_ns` | 差分的代表时刻为两个真实点的中点；拟合导数代表时刻为当前帧 |
| `host_velocity_ready_ns` | Jetson本次位置/速度处理完成的单调时钟时刻；不等于速度所对应的观测时刻 |
| `velocity_sample_count, velocity_window_span_ms` | 实际样本数、观测窗跨度 |
| `velocity_fit_residual_rms_mm` | 二次位置拟合残差RMS |
| `velocity_fit_std_mm_s` | 基于独立同方差残差假设估算的拟合斜率标准差；不是经实测验证的物理速度精度 |
| `velocity_reason, velocity_method` | 原因及方法：`none`、`two_point_difference`、`causal_quadratic_endpoint_fit` |
| `velocity_metric_valid` | 当前固定false，位置/时间/球心物理资格未因求导而升级 |

## v0.3短缺测与预测

两个真实有效点即可输出初步差分，5点后切换二次拟合。时间差先作整数ns相减再转换秒，未用网络到达节拍。最多2帧纯视觉缺测可保留真实历史，恢复后接续计算，窗口不插入虚构测量。两次有效观测间隔上限150ms、小于1ms则拒绝求导。重连、控制器参考变化、角度/时钟/定位异常仍清空历史。

| 新字段 | 定义 |
|---|---|
| `velocity_predicted_mm_s` | 与观测速度分开的恒速保持预测；无预测则null |
| `velocity_prediction_available` | 在缺测帧时刻有数值预测，不能据此直接消费 |
| `velocity_prediction_usable` | 当前真实会话、参考/槽角健康且预测年龄上界不超过100ms |
| `demonstration_velocity_prediction_usable` | 模拟数据专用标志，不作为真实RL输入 |
| `velocity_prediction_source_ns` | 最近真实速度的有效代表时刻，CAM2时钟 |
| `velocity_prediction_timestamp_ns` | 本次缺测帧的read-return时刻，CAM2时钟 |
| `velocity_prediction_horizon_ms` | 从源时刻到缺测帧的外推时长 |
| `velocity_prediction_age_upper_ms` | 从源时刻到当前消费/发布时刻的年龄上界，每次读取重新核对 |
| `velocity_prediction_method` | `constant_velocity_hold`，不是加速度动力学预测 |

预测存在时，当前`velocity_candidate_mm_s`仍为空、观测速度可用位为false，不能用预测冒充真实点。旧字段`prediction_used`仍表示CAM2观测的原始标志，速度预测必须检查独立的`velocity_prediction_*`字段。超过预测时长、第三次连续缺测、断线或停止后，不允许消费该预测。输出心跳不是新的观测帧。

仅消费位置/当前观测的程序可以完全忽略预测字段。若下游明确允许速度预测，应独立判断`velocity_prediction_usable`，并把UDP发布后的排队时间加到`velocity_prediction_age_upper_ms`后再次检查100ms门限，不能沿用观测速度的可用位。预测不增加真实位置样本数。

位置的几何求交未改变。`host_position_ready_ns`沿用兼容字段名，现在包含本次附加速度计算完成的时刻；若速度就绪，`host_velocity_ready_ns`与其相同。所有速度仍为滑槽相对坐标导数，不是惯性世界速度。

## UDP消费示例

```python
import json, socket, time
s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
s.bind(('127.0.0.1', 18768))
last = None
while True:
    value = json.loads(s.recv(8192))
    key = (value['session_id'], value['frame_id'])
    if value['simulated'] or not value['position_candidate_usable']:
        continue  # 在RL侧执行约定的缺测策略
    if key == last:
        continue  # 心跳或重复消费不作为新测量
    # UDP也可能排队：把发布至本次消费的同机时间补入年龄上界。
    age_upper = value['estimated_age_ms'][1] + (time.monotonic_ns()-value['host_publish_ns'])/1e6
    if age_upper > 100:
        continue
    last = key
    candidate_mm = value['candidate_position_mm']
    velocity_mm_s = value['velocity_candidate_mm_s'] if value['velocity_candidate_usable'] else None
```

这只是最新候选的读取示例，不构成RL失测、停控或执行器安全策略。新CAM2会话更换UUID，不能仅凭frame_id判断跨会话顺序。时间戳以整数ns传递；曝光资格仍为false。
