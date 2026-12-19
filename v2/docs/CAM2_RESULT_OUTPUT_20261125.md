# CAM2触屏与AIMO v1结果输出

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

v0.5.1已完成一次实际60秒USB网卡传输：1801帧生成、发送、接收、ACK全部匹配，单连接无间断/协议错误，END正常；用户ROI为310,410,1300,260。read→result平均16.71ms，结果→编码平均1.63ms，接收约30.009Hz；时钟估计不能充当精确单向时延。详见[USB输出实测](CAM2_USB_OUTPUT_20261126.md)。当前坐标行也已恢复，输出开关保持ON。

v0.5.0几何更新：ROI可配置，HELLO.pixel.roi_xywh声明本次实际软件裁切；FRAME仍96字节，u/v仍为1920×1080全图坐标，mode_id=1继续表示SDK全图坐标/读帧时间语义，下游不得再次加ROI偏移。下文固定400,460,1300,260是历史基线示例，不再是所有会话的固定值。详见[可配置ROI](CAM2_CONFIGURABLE_ROI_20261126.md)。

安装更新：用户随后要求安装，v0.4.2已部署，35项文件哈希核对通过，保存的设置与最近采集指针未变，旧版已备份。仅安装与文件完整性核对，未启动App/相机或执行测试。下文“尚未部署”描述首次打包时的状态。

v0.4.2源码/安装包新增独立OUTPUT页，开放已有output_enabled、bind、port、max_age_ms（10～1000ms）、ack_timeout_ms（50～5000ms）的触屏编辑、校验、保存及启动确认；点击主页OUTPUT进入，BACK返回主页，编辑APPLY返回当前页，SAVE或START持久化，下一次采集生效。仍是固定USB网卡TCP/AIMO v1单客户端，不新增UDP/串口/未标定角度输出，不改后端流控或默认值。按用户本轮要求不做测试；本版只静态检查和打包，尚未部署，板端仍v0.4.1。

2026-11-25，App v0.4.0。实施范围为源码、静态检查、安装包准备；用户要求暂不测试，因此未运行单元/回放/网络/硬件测试，未安装或启动新版。此前v0.3.2性能和421项测试不能视为本版验证结果。

后续v0.4.1按用户追加要求部署，并加入手动补光：配置、结果及STATUS运行页的LIGHT开关立即生效并保存，跟踪与面板共用camera_light惰性单例持有的B25句柄，避免重复申请GPIO；启动使用keep策略，正常停止不覆盖最新灯状态，退出App关灯且保留保存值。CLI可显式指定 `--light on/off`，默认on。开关事件带单调时间戳写入本机日志，不改变AIMO帧格式；HELLO中的initial_light是启动请求策略，不能当作每帧灯状态。v0.4.0的“仅静态检查”是历史记录，v0.4.1具体部署核对见交接记录，未做运动/吞吐性能验收。

## 当前接口选择

沿用USB网卡，不改成UVC、串口、USB gadget或外设DMA。CAM2默认监听IPv4 `10.6.100.1:18766`，Jetson/PC作为单个TCP客户端。没有视频负载、远程START/STOP或自动设置USB接口。连接只在采集启动后提供；配置页停留期间不监听。服务绑定失败会重试，跟踪继续；界面与会话文件报告错误。

当前模式ID=1：1920×1080 SDK NV21单通道，软件ROI `(400,460,1300,260)`，请求30FPS，8ms/gain1024，YOLO26＋原生白亮斑细化。发送全图u/v；ROI已在算法输出中加回，接收端不得重复加偏移。未来硬件裁切、镜像、缩放或相机模式改变须更新坐标元数据/模式约定，不能直接复用本版映射。

不输出未经标定的球心、速度、位移或有效α。球面亮斑与球心的映射尚未接入，因此观察到亮斑、建立YOLO关联、连续粗锁定这三件事分别表示，不能等同于毫米级测量有效。

## 帧格式

所有整数和浮点均为网络字节序；float为IEEE754 binary32。每个包先有16字节固定头。FRAME负载80字节，合计96字节。JSON包UTF-8编码，负载上限16384字节。CRC32为zlib/IEEE CRC32，覆盖头部前12字节和完整负载，跳过CRC字段自身。

| 头偏移 | 字段 | 长度 |
| --- | --- | --- |
| 0 | magic ASCII `AIMO` | 4 |
| 4 | version=1 | 1 |
| 5 | kind | 1 |
| 6 | reserved=0 | 2 |
| 8 | body_length | 4 |
| 12 | CRC32 | 4 |

kind：1 HELLO、2 FRAME、3 END、4 HEARTBEAT、5 ACK、6 SYNC、7 SYNC_REPLY。错误/截断/CRC不一致会断开该连接，不试图在错误字节中重新同步。客户端重新连接时从新HELLO开始，服务端不回放历史。

FRAME相对于负载起点的布局：

| 偏移 | 类型 | 字段/含义 |
| --- | --- | --- |
| 0 | 16 bytes | session UUID，RFC4122原始bytes |
| 16 | uint64 | frame_id，本次应用采集序号，从0递增；不是CMOS帧号 |
| 24 | uint64 | read_ns，CAM2 CLOCK_MONOTONIC读帧返回时刻 |
| 32 | uint64 | result_ns，算法完成时刻，早于释放共享槽/网络/日志 |
| 40 | uint64 | send_ns，开始编码本包时刻，早于sendall调用 |
| 48 | float32 | 全图u；缺测为NaN |
| 52 | float32 | 全图v；缺测为NaN |
| 56 | float32 | alpha_rad，当前固定NaN |
| 60 | float32 | 关联YOLO置信度，缺失NaN；不是球心精度概率 |
| 64 | uint32 | flags |
| 68 | uint16 | state |
| 70 | uint16 | source |
| 72 | uint16 | reason |
| 74 | uint16 | mode_id=1 |
| 76 | uint32 | 本session累计未发送计数，饱和时置标志 |

flags各位：0 HAS_GLINT（有效且在图内的原始亮斑坐标），1 CURRENT_ASSOCIATION（本帧YOLO关联），2 TARGET_LOCKED（连续粗目标锁定），3 PREDICTION_USED，4 BALL_CENTER_VALID，5 ANGLE_VALID，6 EXPOSURE_TIME_VALID，7 UNSENT_SATURATED。**当前模式禁止设置第4～6位**。存在亮斑时也可能没有目标关联；下游必须同时参考身份、状态、原因和时间，不得仅检查坐标非空。当前算法行本身prediction_used=false，COAST也不会伪造预测像素。

state：1 ACQUIRING、2 COARSE、3 FINE（预留，当前白亮斑链仍是COARSE身份状态）、4 COAST、5 LOST。source：0无像素、1原始白亮斑。reason：0 ok、1 no_glint、2 ambiguous、3 no_association、4 acquiring、5 coast、6 lost、7 invalid_pixel、255 other。reason按歧义、COAST/LOST、无关联、像素检查、采集状态的优先级生成；原始细分算法原因仍保留在本机observations日志。

## 握手、发送和计数

服务端先发HELLO JSON，声明session、模式、完整画面尺寸、ROI、坐标类型、时间参考、clock_id（含Linux boot_id）、标定pending、帧长度及流控参数。capture字段中的曝光/增益/帧率是请求配置，实际SDK读回值另见本机config，不代表接收端已验证实际传感器模式。

接收端返回ACK：负载为 `16字节session UUID + uint64序号`，HELLO使用UINT64_MAX。2秒内未确认则关闭连接。之后每个FRAME都需ACK其session和frame_id；错误ACK会断开。接收脚本在解码及完整性检查通过后立即ACK，再做文件/终端输出。ACK表示接收程序已解析，不表示RL已消费、落盘或控制执行。

最多一个在途FRAME和一个可替换待发观测。当前帧通过 `offer()`只复制小字典/更新短锁内状态；socket、编码、状态文件及心跳在CPU1继承亲和性的后台线程处理。旧待发观测可被替换，已发在途帧不能撤回。默认100ms是**编码前对read_ns年龄的限制**，不是USB最坏延迟保证。250ms未收到帧ACK会断开；重连仅发送新观测。用户可通过配置文件调整max_age_ms=10～1000、ack_timeout_ms=50～5000。

累计计数保留在本机 `capture/result-status.json`（约1Hz原子替换）、结束时 `capture/result-output.json` 和summary.json：

- offered：提交给发布器的全部算法帧，包含缺测。
- sent：sendall成功返回的FRAME数；acked：收到合法ACK数。
- no_peer：没有完成握手时略过的观测；replaced：待发被新观测替换；expired：取出后年龄超限；disconnect_pending/close_pending：断开/关闭时丢弃待发。五者之和写入FRAME的unsent_total。
- unconfirmed：断连或关闭时仍在途/部分发送、未获得ACK的发送尝试；可能已被接收，不能当作确定丢包，也不计入unsent_total。
- connections、errors：成功握手次数与输出错误次数。frame_id跳变表示应用观测未送达该客户端，不能解释为传感器掉帧。

未连接时不保留待发历史。状态页仍显示最新本机观测。网络输出关闭的GUI会保留仅遥测线程；旧CLI不启用输出且无status路径时不创建发布器。网络慢端不会直接在帧线程中执行I/O，但线程调度、GIL、小锁和1Hz状态写入仍有成本，未实测。不应以旧基线宣称新版无额外开销。

正常停止会排空算法队列并发送END摘要，接收端可能在END前收到尚未确认的最后一个FRAME；END不保证它已ACK。网络失败不阻止本地跟踪；本地日志写入失败延续原链路的显式报错行为。无限时长运行目前仍有诊断磁盘增长，无自动轮转。

## 时间戳与接收端

read→result可在CAM2同一时钟域内直接计算。send_ns仅是包编码开始时刻，不是USB DMA完成或线上发包时间。没有CMOS帧ID/曝光时间戳，read周期和应用序号不能证明传感器没有重复/丢帧。此输出不新增硬件时间同步。

SYNC负载uint64 `t0`（接收端单调时钟），SYNC_REPLY为3×uint64 `t0,t1,t2`（t1为CAM2收完整请求、t2为编码回复前）。接收端t3为收完整回复，设备减接收端的时钟偏移估计区间为 `[t2-t3, t1-t0]`，网络往返估计为区间宽。t1/t2间的解析、处理时间从往返中扣除。

接收工具初始做5次交流，再约10秒更新，保留最近8次中15秒内最低往返样本，记录估计read→receive年龄区间及estimated_stale/estimated_within_limit/uncertain；无样本则unknown。该区间忽略时钟漂移与实现时间戳误差，**只是诊断估计**，不能代替硬件同步或已验证的控制时效判定。新的session/boot_id须重新建立估计。结果JSONL使用None表示wire里的NaN。

工具：`v2/tools/receive_glint_results.py`，纯标准库，PC和Jetson均可用；同目录放协议模块。可用 `--seconds 60` 限时（读包等待可能超过边界至超时/下一心跳），默认直到END/断开/Ctrl+C。文件以x模式新建防止覆盖。当前断开后明确退出，由调用者重新连接，不自动重试或混合session。接收日志未落盘的数据在异常断电时不保证完整。

## 触屏和资源边界

v0.4.0菜单启动只开配置屏，START确认后才开相机/机身补光。DARK在捕获前关闭Display/TouchScreen；STATUS低频UI线程保留显示、触控STOP，算法主线程继续负责相机、Maix退出标志和信号。CPU0相机/NPU、CPU1后处理分工未改；输出线程继承consumer的CPU1，UI线程是可选额外开销。配置与界面不访问同一正在使用的Display：状态线程退出并join后才关闭/重新打开。SDK显示调用若阻塞，停止界面等待它返回，不并发强行关闭资源。

触屏停止通过threading.Event在完整发布一帧后检查，再走原有排空与恢复路径；不丢弃共享槽中的当前帧。App硬件退出和SIGUSR1使用原Maix退出路径。捕获函数保持在主线程，避免Python信号处理器只能在主线程安装的问题；多进程spawn导入App不创建UI/相机/网络。每次结束恢复producer普通nice、主线程CPU亲和性和AI ISP，GUI可以开始下一次会话。设备关机/断电不在此保证内。

Display背光使用[官方set_backlight接口](https://wiki.sipeed.com/maixpy/doc/en/vision/display.html)，0～100百分比；配置页设50。运行DARK沿用旧的无显示关背光路径，未修改系统最大背光配置、自启动或launcher服务。

后续实机验收应覆盖安装与启动、DARK/STATUS/重复开始停止、USER退出、补光/背光/AI ISP恢复、USB连接/断开/慢端/重连、CRC和会话校验、连续运行/磁盘空间、时间戳/计数及相对v0.3.2的性能变化。**本轮仅列计划，没有执行上述测试。**
