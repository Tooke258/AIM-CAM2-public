# CAM2 无桌面低延迟App入口

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

2026-11-22。沿用停止桌面的优化方向，新增独立实验App「AIM 低延迟」（`aim_glint_30`），版本0.1.2。模型、原生库和Python依赖全部打入安装包，安装后不依赖 `/root/aim-*` 开发目录。此前板载「AIM 钢球跟踪」保留。

## 运行方式

从菜单选择App后，自动采集一次，默认120秒；默认不创建显示通道，不刷新预览，补光由算法进程独占B25，背光保持关闭。复用1080p NV21→软件ROI→YOLO26→原生高光双核流水线、30FPS构造参数、AI ISP OFF、8ms曝光/gain1024、采后预览、有限窗口延后GC，关闭详细/轻量探针与CRC。原始亮芯仍非标定球心或合格α，measurement_valid/angle_valid保持false。

新增显式 `--app-exit` 选项，默认基准测试行为不变。App退出标志在完整一帧发布后检查，随后正常发送EOS、排空消费槽、关闭相机、保存全部已完成观测与采样预览。App封装层负责恢复原AI ISP与信号处理器，不执行systemctl。SIGUSR1是板测的提前停止入口；USER键的实际手动操作仍需单独确认。

[官方App框架](https://github.com/sipeed/MaixCDK/blob/main/docs/doc/convention/app.md)说明App退出后再返回launcher。[官方自启动](https://wiki.sipeed.com/maixpy/doc/en/basic/auto_start.html)可跳过菜单。本轮通过官方switch_app生成启动请求，并对精确匹配的桌面UI发SIGINT完成切换，由既有launcher_daemon实际拉起App；不是用户手指点击验收。全程保留launcher.service，不从App内部停止自身所在的服务组。启动日志记录UI已退出、App属于launcher.service cgroup。

## 封装复验中修复的资源问题

0.1.0封装层与算法层重复申请补光GPIO，导致GPIO申请失败；0.1.1修复GPIO所有权后，又发现正常桌面退出会unexport PWM3，封装层直接写缺失路径触发错误。失败记录与配置恢复证据保留，不计入时序结果。0.1.2由算法层独占GPIO；背光通道不存在时不重新初始化Display，正常保留无显示状态。故障退出后AI ISP也已恢复1。

本版是有限内存诊断采集入口，单次1～120秒；当前会把轨迹和约5Hz采样预览保留在RAM，不能作为无限运行的部署版。下一阶段应引入有界结果缓冲与下游输出接口，再验证连续运行和低频UI开销。未启用开机自启动，避免将有限诊断窗口当作最终运行生命周期。

## 实机结果

| 实机路径 | 帧数/亮芯 | 采集时长s | 输出Hz | 延迟P50/P95/P99/max ms | 输出间隔P95/max ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| normal | 2702/2702 | 90.026 | 30.008 | 19.23/20.05/23.76/33.59 | 34.17/49.93 |
| stop | 368/368 | 12.226 | 30.057 | 19.19/20.12/22.66/40.21 | 34.12/54.45 |

normal为请求90秒后正常结束；stop为请求120秒、ready后等待12秒再对session PID发送SIGUSR1。两次均在launcher.service内运行，桌面UI不存在，退出后菜单UI恢复。SIGUSR1请求经App退出标志走正常收尾，未强制终止相机进程。轨迹、producer序号、共享槽代次和源PTS逐帧配对通过；采集期GC事件为0，结束恢复开关。

不能把12秒短测试当成长时间稳定性验收。当前静态场景亮芯检出数量不是真实球心正确率；时间戳仍是read返回，延迟不含曝光及读取前的采集链。normal仅一轮，不能据此宣称每帧严格满足33.33ms。

带完整状态图的回放（预览约5Hz采样，不是30FPS逐帧录像）：

- normal 回放（原始附件未公开）
- stop 回放（原始附件未公开）

收尾：App和算法工作进程均退出、launcher.service active、菜单UI恢复；AI ISP回到1、补光1、背光0。0.1.2安装包已保留在PC输出staging-v4/dist及板端/root，28项包内文件SHA与安装后manifest一致。开机App选择保持未设置。下一轮先做有界结果缓冲和连续输出，再接最小状态界面；不将120秒内存采集入口直接设为生产自启动。

## 代码与产物

400项本地测试通过、0跳过，新增参数兼容、限制窗口、异常恢复原AI ISP/argv/信号处理器、PWM未export处理与依赖包闭合检查。算法本身、模型和识别门限未改变。

代码位于 `v2/maixcam2_glint_app`，入口说明见[README](../maixcam2_glint_app/README.md)。打包工具为 `v2/tools/prepare_glint_app.py`，官方maixtool 1.4.4 release后通过app_store_cli安装。打包依赖隔离在PC输出目录，未修改全局Python环境。输出根目录为 `/workspace/project/outputs/cam2-glint-app-20261122`；精简证据冻结到 `data/cam2-glint-app-20261122`，附SHA256，未Git。
