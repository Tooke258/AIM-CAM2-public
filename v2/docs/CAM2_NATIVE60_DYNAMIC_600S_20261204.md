# 原生60 FPS动态600秒压测（2026-12-04）

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

用户确认现场后，使用原安装v0.2.1的独立副本，请求原生60 FPS采集/60 Hz输出、1920×260软件ROI、3ms曝光、补光开启、预览关闭。跟踪器名义dt为1/60秒；CPU0异步NPU、CPU1采集/亮斑/发送沿用原冻结配置。PC v0.3核心同时解算位置和速度候选，控制板状态目标60Hz。原30基线与安装包不更新。

正式往复期间协调器只检查PC本地进度文件，不向CAM2反复发SSH状态查询；此前静态120秒压测的协调器持续做SSH状态轮询。监控负载不同也属于对照限制，不能把两轮差异全部归因于小球是否运动；没有额外实验，不能认定SSH轮询就是静态长尾的原因。

沿软件水平−0.037rad，±3°、20秒周期往复600.013177秒，5秒起止渐变；起步/停靠参考−0.273rad，30秒缓升/缓降，结束失能并核验10秒。原协调器成功：True；独立检查：True。

| 指标 | 正式运动段 |
|---|---:|
| 接收帧／位置候选／可用速度 | 36002／35996／35994 |
| 当前高光非空／搜索阶段 | 36002／{'LOCAL': 35968, 'CORRIDOR': 34} |
| PC结果频率 | 60.0009Hz |
| read→检测平均／P95／最大 | 5.309／6.379／23.049ms |
| read→检测超过16.667／33.333ms | 34／0帧 |
| SDK读帧间隔平均／σ／最大 | 16.668／0.942／44.192ms |
| PC结果间隔平均／σ／最大 | 16.666／1.079／43.152ms |
| PC新增速度计算平均／P95 | 0.051／0.060ms |
| 五点速度窗口实际跨度平均 | 66.668ms |
| read→PC速度就绪中点估计平均／P95／最大 | 8.995／11.277／34.701ms |
| 固定60Hz结果相位σ／方差／末端偏移 | 8.825／77.887／-9.228（ms、ms²、ms） |
| 控制板状态实测频率／最大间隔 | 59.896Hz／350.618ms |
| 正式阶段应用层序号缺口 | 0 |

分阶段read→检测：`{"LOCAL": {"n": 35968, "mean": 5.29525751540258, "p50": 5.200432, "p95": 6.3540358, "max": 15.057454, "std": 0.5644426828813264}, "CORRIDOR": {"n": 34, "mean": 19.69845155882353, "p50": 19.6905045, "p95": 20.81619825, "max": 23.049003, "std": 0.8674225287441488}}`。速度质量：`{"fitted": 35992, "unavailable": 7, "preliminary": 3}`；不可用段：`[{"first_frame": 38091, "last_frame": 38098, "frames": 8, "start_s": 591.246134885, "end_s": 591.363183333}]`。缺测不插值，预测另列，本轮可用预测0帧。

约591.246～591.363秒，F38091～F38098连续8帧速度不可用，均保有高光观测。F38091在读帧时配对槽角年龄仍约241～242ms，位置候选可算，但到PC计算时最新槽角快照已超过250ms，因此速度未被标记可用；F38092～F38097共6帧因槽角过期拒绝位置/速度，F38098回读恢复后重新预热。这与视觉脱锁不同。控制板状态到达的最大空档350.618ms，现有记录不能独立区分固件、USB串口、PC所有者调度或日志I/O中的具体原因，不能通过放宽有效性门限掩盖。

## 长尾与收尾

正式段超过30ms的SDK读帧间隔共1次，详见dynamic-audit.json，逐项包含读调用耗时及前帧计算耗时。区分供帧/读调用附近的长尾与CORRIDOR重搜计算长尾，不凭单个平均值判断60Hz节拍已稳定。

最大PC输出间隔位于F23594→F23595，距首个正式读帧约349.684秒：读帧间隔44.192ms，PC接收间隔43.136ms，结果间隔43.152ms。当前帧read→检测5.511ms、read→发送编码开始6.182ms，PC接收→速度就绪0.360ms。编码开始→PC接收的跨时钟区间保留于largest-output-gap.json；它包含板端socket发送、USB/TCP及PC接收调度，不能直接当作USB物理传输耗时。

发送计数含预热/回平和后置记录：`{"offered": 39170, "sent": 39102, "acked": 39102, "no_peer": 68, "replaced": 0, "expired": 0, "disconnect_pending": 0, "close_pending": 0, "unconfirmed": 0, "connections": 1, "errors": 0}`。NPU辅助分支：`{"accepted": 39170, "replaced": 0, "input_busy_dropped": 0, "processed": 39170, "backend_errors": 0, "result_overwritten": 39135, "pending_canceled": 0, "copy_errors": 0, "lookups": 34, "lookup_busy": 0, "usable_lookups": 34, "max_processing": 1, "max_pending": 1, "result_capacity": 1, "failed": false, "forced_stop": false}`。独立检查：`{"original_success": true, "full_motion": true, "shutdown": true, "park": true, "one_end": true, "wire_solution_equal": true, "sent_acked_received": true, "zero_sequence_gaps": true, "zero_sender_errors": true, "camera_app_clean": true, "camera_restored": true, "launcher_restored": true, "original_installation_unchanged": true}`。最终失能状态：`{"stage": "after_disable", "target_rad": -0.273, "host_ticks": 4656537717337, "angle_rad": -0.272, "speed_rpm": 0.0, "current_a": -0.0, "enabled": false, "drive_enabled": false, "explicitly_disabled": true, "feedback_ok": true, "zero_set": true, "angle_mode": true, "fault": 0, "bus_off": 0.0, "lower_rad": -0.36, "upper_rad": 0.36, "phase": "after_disable", "receive_ticks": 4656537717337}`。原始成功/失败标记保留，不由审计覆盖。

**图像留存于私有归档：完整动态状态**

## 尚不能确定、不能肯定或不能推断

- 原生60模式与30模式的成像配置不同；本轮复用30内参/中心线先验只用于候选及压力观察，不代表已完成60模式精标。候选数量不是定位准确率；高光到球心映射、投影中心和槽几何仍未精标，位置/速度物理资格为false。
- 无独立逐帧位置或速度真值，也未保存原始逐帧影像。候选速度峰值不能单独作为真实碰壁/反弹速度；动态回放仅是记录状态图。
- 起点是SDK读帧返回而非曝光；跨时钟中点为区间估计，不是精确单程延迟。应用层无序号缺口不证明无传感器曝光丢帧。
- 本轮600秒动态和此前120秒静态/动态、600秒原生30工况不同，不是同帧严格A/B，也不证明无限运行、RL闭环或最坏16.667ms保证。读调用墙钟不能独立分清驱动供帧与CPU调度。
- 五点拟合在60Hz下覆盖约66.7ms，在30Hz下约133.3ms，时间平滑强度不同。不能把两轮速度波形差异直接解释成准确率提升或下降。

原始会话：`/workspace/project\outputs\native60-motion-600s-20261204-d2b02d70`。保留PC wire/solutions、控制板状态/事务、板端逐帧观测、原生60独立副本及停止恢复记录。
