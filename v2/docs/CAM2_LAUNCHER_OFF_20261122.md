# CAM2 停止桌面服务的30FPS对照

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

2026-11-22。用户提出封装独立App后去除桌面负载。本轮暂时停止系统桌面启动服务，测量无探针下的实际收益。只修改有限测试窗口的运行状态，不disable、不更改开机配置。

## 机制与部署选择

本机 `/etc/systemd/system/launcher.service` 启动 `/maixapp/apps/launcher/launcher_daemon`；桌面UI `/maixapp/apps/launcher/launcher daemon` 是其子进程，同属该service cgroup。实测KillMode=control-group、Restart=no。使用 `systemctl stop launcher.service` 同时结束这一组的UI和启动守护进程，避开单独kill UI可能触发重启的问题；SSH、USB网络、MaixVision、摄像头驱动服务保持原状态。因此测量的是“整个launcher服务开关”，不能拆成UI单项贡献。

[官方App框架说明](https://github.com/sipeed/MaixCDK/blob/main/docs/doc/convention/app.md)描述：选择App后运行App，退出App后再启动launcher。[官方自启动文档](https://wiki.sipeed.com/maixpy/doc/en/basic/auto_start.html)支持通过设置或 `/maixapp/auto_start.txt` 跳过菜单直接进入App。因此最终优先沿用官方App生命周期：开机进入AIM、运行时无需后台桌面、退出时恢复菜单。不能把当前SSH后台运行测试直接等同于已封装App的资源表现；封装后还应检查实际进程，确认UI退出。

本轮没有永久停掉launcher，也没有创建第二个抢占摄像头的开机服务。独立systemd视觉服务是另一种部署方式，官方指出这会绕开MaixVision停止App的机制，须处理相机/屏幕资源互斥。独立App前端本身的刷新成本也不包含在本轮；建议后续以低频状态刷新、按需预览为起点实测。

封装时不要把本轮的 `systemctl stop launcher.service` 原样塞进App内部：KillMode=control-group会同时停止该服务组内的子进程，若AIM由该服务直接启动，可能连AIM自己一起结束。应让框架正常从菜单切换到App；只有脱离launcher管理的独立服务部署，才考虑整体停用launcher。运行App与回到桌面是两种工作状态，停止测试不等于删除桌面文件或取消设置入口。

## 固定条件与验证

ON-A / OFF-B / OFF-C / ON-D 四组各90秒，无轻量或详细探针、无nice修改。沿用官方SDK1920×1080 NV21，构造请求30FPS，软件ROI `[400,460,1300,260]`，AI ISP OFF，曝光8000µs、增益1024、AWB Auto。模型、原生库、门限、双核分工、共享槽、预采集GC、紧凑轨迹、关闭CRC、采后预览、采集窗口延后循环GC均相同。CPU0采集/前处理/NPU主机调用，CPU1头解码/目标关联/原生高光检测。

新增 `LauncherServiceScope` 与 `--launcher-controls`，只接受初始active且control-group的launcher服务。每次OFF运行结束或异常时恢复，停止失败也尝试恢复，记录前/中/后状态。测试前已实机验证active→inactive→active；另有15分钟临时恢复计时器兜底，收尾时撤销。396项测试通过，0跳过，含停止中途失败恢复、原本inactive不修改、ABBA矩阵不引入探针/优先级变化、子测试异常恢复service与AI ISP。

延迟是SDK read返回→算法完成，不是曝光→结果。没有硬件曝光帧ID，不保证唯一曝光或零传感器丢帧。静态亮芯检出数量不是真实圆心准确率，当前measurement_valid/angle_valid仍为false。

恢复桌面还会重设显示背光，ON-D运行中读到PWM duty_cycle=47500。本轮未将显示硬件状态单独固定为控制量，因此结果代表停止整个桌面服务的总体收益，不能将全部差异严格分摊为纯CPU竞争贡献；也不用于亮斑定位精度比较。收尾再次将背光置0并读回，避免桌面重启覆盖此前的关背光要求。

## 实测结果

| 各90秒 | 输出Hz | 帧数/亮芯 | 延迟P50/P95/P99/max ms | 输出间隔P95/max ms | ≥50ms间隔 |
| --- | ---: | ---: | ---: | ---: | ---: |
| launcher-on-a | 30.013 | 2702/2702 | 23.34/28.43/39.88/59.57 | 37.92/70.14 | 16 |
| launcher-off-b | 30.008 | 2702/2702 | 20.06/21.05/24.58/39.49 | 33.98/45.06 | 0 |
| launcher-off-c | 30.008 | 2702/2702 | 20.19/21.03/24.99/36.91 | 33.91/51.91 | 1 |
| launcher-on-d | 29.995 | 2700/2700 | 23.38/29.26/43.92/68.45 | 37.85/68.82 | 16 |

两轮同配置合并的逐帧统计（不跨运行拼接输出间隔）：

| 桌面服务 | 帧数 | 延迟P50/P95/P99/max ms |
| --- | ---: | ---: |
| on | 5402 | 23.36/28.82/41.80/68.45 |
| off | 5404 | 20.13/21.04/24.70/39.49 |

合并P95变化 -7.78ms（-27.0%），中位变化 -3.23ms。ABBA仅重复两次每种配置，最大值不是硬上界；本轮不与此前带轻量探针的组直接计算加速比。

| 组 | CPU0段P50/P95 ms | CPU1段P50/P95 ms | 高光原生P50/P95 ms | 静态中心标准差x/y px |
| --- | ---: | ---: | ---: | ---: |
| launcher-on-a | 15.02/19.03 | 7.04/11.09 | 0.75/1.49 | 0.043/0.054 |
| launcher-off-b | 13.82/14.32 | 5.79/6.29 | 0.73/1.05 | 0.050/0.027 |
| launcher-off-c | 13.92/14.53 | 5.82/6.20 | 0.73/1.07 | 0.040/0.026 |
| launcher-on-d | 15.08/19.22 | 7.07/11.58 | 0.76/1.58 | 0.049/0.022 |

分位数不能逐项相加，静态抖动也不能当作真实圆心误差。没有探针分解的慢帧不能精确归因于某个调度对手。

四组完整状态曲线回放（预览约5Hz采样、源PTS播放，非逐帧30FPS录像）：

- launcher-on-a（原始附件未公开）
- launcher-off-b（原始附件未公开）
- launcher-off-c（原始附件未公开）
- launcher-on-d（原始附件未公开）

收尾核验：launcher已恢复active，桌面UI重新启动且nice为0，开机enabled状态与原值一致；AI ISP恢复1，补光保持1，背光0；临时恢复计时器已撤销，采集工作进程全部退出。原始恢复读回见final-service.txt、final-desktop.json、final-state.json。

## 产物

完整原始输出、完整状态图回放及源PTS采样预览位于 `/workspace/project/outputs/cam2-launcher-off-20261122`。精简证据和实测代码冻结至 `data/cam2-launcher-off-20261122`，附SHA256。没有Git提交。
