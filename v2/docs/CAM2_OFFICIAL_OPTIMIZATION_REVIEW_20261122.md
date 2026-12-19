# CAM2 官方资料复核与优化顺序

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

已完成后续 [AI ISP 实测对照](CAM2_AIISP_AB_20261122.md)：官方入口 ON/OFF 纯采集均约 60 Hz；完整链 ON 约 27.9、OFF 约 34.7 Hz，OFF 静态亮芯波动略增。原配置已恢复 ON。下文为制定该实验时的资料复核，不应把当时入口约 25～26 Hz 当成当前硬上限。

2026-11-22。用户要求先查官方手册，再选择优化路径。本轮只查资料、下载官方示例并整理已有测量，未执行 AI ISP 开关或修改系统配置。

## 优先结论

先解决纯采集路径当前约 25～26 Hz、ISP 输出约 30 Hz的问题；之后统一 SDK/缓冲区所有权，再优化同帧小图。当前 NN 约 5～7 ms，继续只压缩 YOLO 耗时不能解决入口限速。最近实验的 [结果与限制](CAM2_IVPS_DIRECT_20261122.md) 必须与本报告一起看。

## 1. AI ISP 有官方开关，值得优先做受控对照

Sipeed 的 [set_ai_isp.py 官方例程](https://github.com/sipeed/MaixPy/blob/main/examples/tools/set_ai_isp.py) 使用 `app.get_sys_config_kv('npu','ai_isp',...)` 读取，使用 `app.set_sys_config_kv('npu','ai_isp','0'/'1')` 修改。[MaixPy Camera API](https://wiki.sipeed.com/maixpy/api/maix/camera.html) 还提供 `get_aiisp_workmode()` 查询实际工作模式。

配置开关与实际工作模式不能混为一谈。现有 [MaixCDK 相机实现](https://github.com/sipeed/MaixCDK/blob/main/components/vision/port/maixcam2/maix_camera_maixcam2.cpp) 在相机初始化时读取配置，并对 SC850SL 1080p60 设置 AI TOPS 级别；`get_aiisp_workmode()` 从 ISP 场景参数读取工作状态。因此 A/B 应在新进程、相机打开前配置，记录配置值、实际工作模式和错误日志，不能假定运行中切配置立即生效。

建议顺序：保存原配置→纯采集 ON/OFF 各测→同场景/同曝光的完整跟踪 ON/OFF 各测→恢复原值。记录源/ISP/IVPS/应用四层计数、帧间隔 P95、亮芯可用率和静态重复性。若 OFF 提速但噪声、拖影或亮芯碎裂变差，继续量化取舍。本轮未做 A/B，不能先下结论说 AI ISP 导致当前 30 Hz。

## 2. 官方免复制入口是 MaixCDK Camera::pop

[Camera::pop 官方接口](https://wiki.sipeed.com/maixcdk/api/maix/camera.html#pop) 返回 `pipeline::Frame*`，说明为不复制内部帧；使用后必须归还/删除，否则会堵住后续采集。[头文件](https://github.com/sipeed/MaixCDK/blob/main/components/vision/include/maix_camera.hpp) 只给它标注 `@maixcdk`；当前本机 MaixPy 4.12.5 也确实没有 Python `Camera.pop`。不能仅升级一份 Python 脚本就假定接口可用。

优先考虑用匹配版本的 MaixCDK 构建一个原生采集/前处理模块，统一 Frame 生命周期。Python 可继续控制应用和展示；原生模块只把已拥有的 ROI/小图及序号交给现有算法。免复制取帧不等于整条链零拷贝：跨进程共享仍需要明确所有权，复制小 ROI 后尽早释放源帧可能比长时间占用整帧更合适。

## 3. IVPS 应按官方初始化、引擎分工和池配置接入

爱芯 [IVPS 示例说明](https://github.com/AXERA-TECH/ax620e_bsp_sdk/blob/main/msp/sample/ivps/README.md) 提供同步 CSC、cropresize、pipeline、公共/私有/用户池及 `/proc/ax_proc/ivps` 的查看方法。[初始化入口](https://github.com/AXERA-TECH/ax620e_bsp_sdk/blob/main/msp/sample/ivps/sample_ivps_main.c) 先初始化 SYS、建立池、再初始化 IVPS。

这要求先确认所有接口实际绑定到同一套匹配 MSP runtime。现有 Python Maix 先初始化相机，再由额外动态库调用 AX 接口，是否共享初始化状态，需要用动态链接、运行版本和驱动计数证明；目前尚未证明它就是异常根因。在已有 Maix 多媒体进程里直接重复 SYS/POOL 初始化不是本报告建议的修复方式，应统一模块所有者或先在隔离的官方示例中验证。

官方组织的 [AX620E image processor 实现](https://github.com/AXERA-TECH/ax-video-sdk/blob/main/src/common/ax_image_processor_ax620e.cpp) 给出了明确参考：

- 仅改几何且为 YUV/NV12，走 VPP；packed RGB/BGR 缩放走 TDP。
- 只改格式，走 CSC；同时改大小和格式，先中间图缩放、再转色。
- 预分配池、保存图像生命周期、处理缓存同步、明确 letterbox 有效矩形。

[官方 PR #2](https://github.com/AXERA-TECH/ax-video-sdk/pull/2) 明确记录了 RGB/BGR 输入走 VPP 失败、改走 TDP 的修复。因此不能把所有 AX 芯片/格式的能力混用，也不能据别处 AXCL 示例推断本机 AX630C 的同步接口一定支持相同组合。当前 NV21 路径的像素结果经过审核，但若要复用官方 image processor，应先建立明确的 NV12/VU 顺序约定，不能只改格式枚举。

## 4. 必须看 CMM 与池饥饿，不只看 Linux 空闲 RAM

[Sipeed 内存说明](https://wiki.sipeed.com/maixpy/doc/zh/pro/memory.html) 区分用户内存和摄像头/NPU 使用的 CMM，提供 `sys.memory_info()`；4 GiB 机型默认划分中 Linux 可见约 1 GiB。这与本机此前观察一致。

现有驱动日志出现 ITP 丢帧、IVPS `BlkMiss`。它们说明应核查缓冲池、帧持有时间和及时归还，但不能单凭 `BlkMiss` 认定物理 RAM 不足。先记录 CMM/池占用及每次取还帧计数，再比较合理池容量；池的总容量与软件排队深度分别控制，不能为了提 FPS 无界积压旧图。

[官方 AX620E RGB stride 修复 PR #4](https://github.com/AXERA-TECH/ax-video-sdk/pull/4) 明确区分 MSP 的像素步幅与 AXCL 的字节步幅。RGB/BGR 字节次序同样遵循 SDK 枚举，而非名字直觉。本机实际 AX RGB888 全帧描述符的 stride=1920，与该说明一致。

## 5. 双缓冲放到入口稳定之后

[Sipeed dual_buff 官方说明](https://github.com/sipeed/MaixPy/blob/main/docs/doc/zh/vision/dual_buff.md) 说明其通过 CPU/NPU 重叠提升吞吐，但返回上一轮输入的结果。当前算法需要同帧 YOLO 和原像素细化，若开启必须保存对应旧帧的 ROI、序号和时间戳，不能把上帧框套到当前图像。

目前保持同步 NN 是合适的基线。先让相机链稳定输出 60 Hz，再比较 NN 双缓冲的吞吐和源帧到结果延迟；吞吐提升与控制延迟下降是两个指标。

## 文档适用范围

官方摄像头教程同页既列出 SC850SL 1080p60，又保留“超过 720p 固定 30fps”的通用旧说明，见 [原文](https://wiki.sipeed.com/maixpy/doc/zh/vision/camera.html)。本机曾经实测出完整 ISP 60 Hz，所以不能拿旧说明解释当前限速；应以 MaixCAM2/SC850SL 的具体初始化 case、匹配版本源代码及分级计数为准。

当前资料保存于 `BASE/cam2-ivps-native-20261122/manual/`。结论是下一轮先做官方 AI ISP A/B 与纯采集基准，同时核对统一 SDK 初始化和池配置；不先扩大重搜、不先重写跟踪器，也不先假定更换图像库能解决入口限速。
