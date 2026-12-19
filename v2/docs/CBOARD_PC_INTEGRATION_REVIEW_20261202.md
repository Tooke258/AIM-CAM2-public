# C-board / QD4310交接包与PC联调接口核对（2026-12-02）

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

交接包可以作为PC本地执行器内环的接入依据。它接收**相对水平的摆杆目标角β_cmd**，不是视觉离轴角α。PC仍需接好视觉观测、空间/运动学解算和控球外环；当前CAM2的原始高光像素不能直接作为ctrl angle输入。

本轮只读取ZIP、核对源码/包内证据、校验固件哈希并枚举本地串口；没有打开COM、发送命令、烧录固件、使能或移动电机，没有修改交接包。

以上为初次交接包审查记录；随后同日完成了下述只读串口复查。本文早期“未打开COM/未读回在机状态”描述仅对应初次审查，不代表复查之后的连接状态。

## 同日追加：实际串口只读复查

后续用户又明确授权执行电机测试，已完成实际±0.020rad小角度运行并确认失能；详见[CBOARD_SMALL_ANGLE_TEST_20261202.md](CBOARD_SMALL_ANGLE_TEST_20261202.md)。下列“未发送动作”仅描述此前只读复查阶段，不代表后续电机测试未执行。

已通过COM12按115200/8N1发送`version`、`status`、`config --list`，正常收到Shell响应；串口已关闭。没有发送enable、disable、目标角、电流、回零或配置写入命令。

| 项目 | 实际回读 |
|---|---|
| 固件 | 2.0.8-single-can1-rtt-inner-loop |
| CAN1 | feedback OK，ID1，1Mbps；TEC/REC/LEC/bus-off均0 |
| 电机驱动 | disabled，fault=0x00 |
| Enabled | No |
| Beam zero | set（不表示已核验本次装配水平零位） |
| 软件角度限位 | −0.360～+0.360rad |
| Angle yaw | −0.506rad，约−29.0° |
| Speed/Current yaw | 0rpm / 0A |
| 当前模式 | current ctrl（仅回读，未切换） |
| 角度/速度PID及电流限制 | 与本报告交接证据记录一致 |

由此确认USB文本命令链路可用，并取得C板报告的电机反馈。实际运动能力、小步响应和当前机械零位仍未验收；本次回读角−0.506rad已超出软件目标角范围，动作前应核对装配姿态和水平参考，不能仅凭Beam zero=set就自动发水平目标或重新设零。它不构成视觉控球闭环已就绪的证据。

**随后用户确认：控制组已完成水平零位校定。** 后续接受C板既有水平零位，PC不额外加水平零偏、不重新设零。上段“零位仍未验收”只描述当时PC尚未取得这项确认；不能由−0.506rad超出软件指令范围推断零位错误。回读时驱动未使能，滑槽自由下垂可以解释该现象，但未实际确认当时机械姿态，因此只保留为可能原因。仍需通过小步响应确认实际运动、视觉正方向与电机角符号；本次用户补充未触发任何使能或动作。

原始响应及PC请求/接收计数保存于`/workspace/project/outputs/cboard-initial-query-20261202/query-69eee93b8eff4bb48c0addb4466374e4.json`。接收循环含人为等待回复结束的静默窗口，不能用其整次事务时长当作电机响应延迟。

本报告交接段中的β_cmd/β_measured采用旧水平零位命名；按最新几何V1约定，它们应理解为θ_cmd/θ_measured，经安装符号/零偏映射后才有β_vertical=θ_horizontal+π/2。

## 文件与身份

输入：`E:/private-archive/xwechat_files/CHAT_USER/msg/file/2026-12/C-board_QD4310_vision_handoff_20261202.zip`。

已解包427个文件，未压缩总量40,669,835字节。两份固件均与包内SHA256SUMS一致：

| 文件 | 大小 | SHA256 |
|---|---:|---|
| cboard/inner-loop-app.bin | 93060 | fd1a3d05ffa57be7c9691013b307e09b014ef09d7de25c94befcf00d6b205135 |
| qd4310/QD4310_V6.4.1.dfu | 94053 | d38a380ad3ee71fe96be730e1124bc58c98e5c72eeef8a3249e48eab08034479 |

代码和12月1日证据的C板版本为`2.0.8-single-can1-rtt-inner-loop`。它是STM32F407 C板这一条执行器链，不与此前设想的STM32H743/FPGA采集板混同。

本机已枚举`COM12`，硬件ID为`USB\\VID_0483&PID_57A1\\386C354F3234`，与源码USBD_VID=1155、USBD_PID_FS=22433一致；USB产品描述源码为`QGimbal Single Motor`。这是设备识别线索，尚未实时读回在机固件版本。

## 当前实际接口

| 项目 | 已核对内容 |
|---|---|
| PC→C板 | Micro-USB，USB CDC文本Shell；终端按115200、8N1、无流控，行尾用CR（`\r`） |
| C板→电机 | CAN1，单个QD4310，逻辑ID 1，交接记录1Mbps |
| 目标角 | `ctrl angle <β_cmd_rad> 0\r`，相对水平的绝对目标角，单位rad |
| 活动轴字段 | 历史命名为yaw；第二轴pitch不活动，固定0 |
| 角度回读 | `status`中的`Angle : yaw:... rad`，不是`IMU Angle` |
| 速度回读 | `Speed : yaw:... rpm`；PC统一成rad/s时乘`2π/60` |
| 其他回读 | 电流A、故障码、CAN反馈、Enabled、水平零点标记、软件限位 |
| 基础查询 | `version\r`、`status\r`、`config --list\r` |
| 内环周期 | GimbalTask每5个1kHz tick执行一次，名义200Hz；不是本轮实测周期保证 |

源码gimbal_ctrl先要求qgimbal.started；enable只是提交启动请求，随后必须靠status确认实际状态。普通AngleCtrl按位置环运行，实验RL前馈只在tune台架分支使用。不要认为此固件已经包含视觉控球RL外环。

`QGimbal::update_attitude()`输出`wrap(zero_pos.yaw - encoder_angle)`，速度和电流也由单轴实现处理过符号。因此PC优先使用已回读的Angle/Speed口径，不能再任意二次取反；画面正方向、机械倾角正方向及外环反馈符号仍需安装核对。

### 不要误接另一份二进制协议

TransmitTask.cpp虽包含CmdType、CRC8及Rx/Tx结构，但它使用USART6；freertos.c没有创建该CommunicateTask。当前USB端由StartShell/retarget的CDC字符队列处理。

因此不能向COM12发送CAM2的AIMO包，也不能把TransmitTask里的结构体直接发到USB。现有CAM2侧是USB网络上的TCP AIMO v1（18766），C板侧是独立USB CDC文本口，PC负责两种协议的转换。

## 几种角度的职责

| 量 | 含义 | 所在方向 |
|---|---|---|
| α | 光轴到球心视线的有符号离轴角 | 视觉/PC几何解算输入 |
| β_measured | 当前实际滑槽倾角的观测候选 | C板回读→PC；需机械映射与时间关联 |
| β_cmd | 控球外环计算的目标滑槽倾角 | PC→C板ctrl angle |

理想接法：

```mermaid
flowchart LR
  CAM[CAM2 像素与观测状态] -->|USB网络 AIMO| GEO[PC 高光映射与视线角α]
  GEO --> STATE[PC 空间解算与运动学状态]
  BOARD[C板 编码器反馈与角度内环] -->|USB CDC 实际角β| STATE
  STATE --> OUTER[PC 控球外环]
  OUTER -->|USB CDC 目标角β_cmd| BOARD
  BOARD -->|CAN1| MOTOR[QD4310]
  MOTOR -->|编码器反馈| BOARD
```

PC本地联调阶段可先采用当前像素接收入口，再逐步增加角度/状态/外环，保留离线回放作为输入。CAM2的AIMO v1目前只保证原始高光像素及状态，alpha为NaN、ANGLE_VALID不置位；需明确升级PC观测层后才能进入几何/控制。不能把白斑坐标、YOLO框中心、视觉α与机械β互相代用。

## 保存参数与限幅

**后续用户授权更新：** 角度环`limit.angle.current.yaw`已由0.240A改为1.00A并获得store保存确认；速度环0.340A、PID及机械零位保持原值。此节下面的0.240A描述为交接包及早期实测历史，不代表当前值。最新配置记录见`v2/configs/cboard-control-baseline-20261202.json`，更新证据见[CBOARD_SMALL_ANGLE_TEST_20261202.md](CBOARD_SMALL_ANGLE_TEST_20261202.md)“限幅更新”。本次修改未使能或运动，未重启复验。

软件限位源码与最终证据为`[-0.360,+0.360] rad`，约±20.6°；交接记录机械下止点约−0.385rad，但不是新的可用指令范围。

最终保存参数见evidence/after-limit.config：yaw角度PID为4.00/0.130/55.0，速度PID为0.0450/0.00560/0；角度环电流限幅0.240A，limit.current.yaw为0.340A。源码编译默认PID和GIMBAL_MAX_CURRENT不同，启动会从Flash加载参数，PC必须读回实际配置，不能拿头文件默认值代替运行值。

源码中limit.current和limit.angle.current分别作用于环路限幅；不能把0.340A理解为所有模式统一的电流上限。PC本地接入先只暴露角度目标接口，保留已有内环参数。

## 联调前需要补齐的接口约定

### 断连与失效处理

交接文档明确指出USB指令链没有主机心跳超时，源码普通角度模式也没有最后主机命令的超时判断。PC断线后，C板仍可能按旧目标运行并继续与电机正常通信；电机CAN反馈正常不能替代主机链路健康。

PC端应记录观测有效性、身份歧义、观测年龄和发送状态，但进程退出/USB物理断线时，仅靠PC发disable无法保证执行。带球持续闭环前，应增加C板独立检查的命令/心跳有效期，并实际验证退出行为。超时动作需要结合台架约定：交接明确失能后杆会受重力下落，不能不加判断地将任何失能都称作安全保持。

### 时间与观测精度

现status只有打印值，没有控制tick、采样时间或请求序号；Angle只打印三位小数，分辨步长0.001rad约0.0573°。打印过程没有提供同一控制周期的整体原子快照保证。

第一轮PC可给请求发送、首字节收到、完整状态收到分别打本机monotonic时间，用区间表示回读时间的不确定性；不能把PC接收时刻当成编码器采样时刻。动态双角度解算前，建议增加紧凑机器回读：观测序号、控制板采样tick、β_rad、ω_rad_s、current_A、enabled、zero、fault，并提高角度文本位数。与CAM2时钟的对标沿用独立步骤，不直接混减三个时钟域。

### 文本解析和确认

Shell有命令回显、提示符和可能的ANSI控制字符，串口read分块不等于完整回复。PC适配器需增量解析、单通道事务排序和超时判断；Setting angle只是Shell回显，不是带应用时刻的执行ACK。内环还会限幅目标，不能用这条回显证明实际已达到或应用了同样的目标。

## 建议的PC接入顺序

1. 使用包内status/config证据做离线解析回归，统一rad、rad/s和字段命名；默认不开串口、不使能。
2. 对已识别端口只读回version/status/config，记录PC时间，核对在机版本、反馈、零点和参数。
3. 用CAM2或保存素材跑PC观测/几何/外环的影子输出，先记录β_cmd而不发送；处理未决亮斑、过期帧和无效几何。
4. 独立验收执行器的小目标跟踪与方向映射，再接外环；持续带球前补C板主机超时。外环频率根据实际视觉/命令/回读时序选择，不由内环200Hz直接推出。

## 尚不能确定、不能肯定与不能推断

- 未打开COM12，不能确认其实际在机版本、使能/故障/零点、电源或参数仍与12月1日证据一致。VID/PID相同不等于在机固件已核验。
- 电机角到实际滑槽角的传动比、符号、水平零位和刚性关系尚未安装核验；不能自动把电机读数视为无误差的β。
- 当前相机焦点、60FPS模式内参适用性、高光→球心映射、转轴外偏几何及相机/控制板观测时间关联未完成资格确认。
- 包内约0.061°的台架角度RMS是历史空杆内环结果，不是视觉精度、带球闭环精度或PC联调结果。
- 本轮没有测文本USB RTT、轮询上限、Windows调度长尾、实际内环周期或连续控制频率，也没有编译或烧录新固件。
- 两份固件与包内清单相符，不等于完成厂商签名验证或确定在机固件内容。

本轮分析产物位于`/workspace/project/outputs/cboard-handoff-review-20261202/`，包括原包SHA/全部文件manifest、未改的解包副本、固件校验结果与只枚举未打开的串口清单。

源码定位：Applications/Shell/ShellPlugs.cpp（查询与ctrl入口）、Core/Src/freertos.c（实际任务）、Applications/Src/GimbalTask.cpp（5ms周期）、UserLib/Gimbal/Gimbal.cpp（目标限幅与内环）、UserLib/QGimbal/QGimbal.cpp（零点与编码器角）、BSP/retarget/retarget.cpp（USB字符队列）。
