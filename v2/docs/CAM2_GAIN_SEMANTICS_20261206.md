# 相机增益控制语义核对（2026-12-06）

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

用户怀疑增益过高。本轮只检查现有源码、采样日志和官方文档，没有连接相机、修改参数或运行新采集。

## 已确认

当前capture_camera.py显式设AeMode.Manual，然后camera_controls.configure_capture调用exposure(request)及gain(1024)。2500µs手测日志记录曝光请求2500、回读2459、analog_gain_requested=1024、system_total_gain_reported=10568、ae_mode=Manual、analog_gain_equality_verified=false。

本地保留的MaixCAM2 SDK源码camera.cpp中，Camera::gain(value)先GetAeParam，value>0时关闭AE并只写tExpManual.nAGain；写nSysTotalGain和nIspGain的两行处于注释状态。随后getter取tExpManual.nSysTotalGain返回。因此请求值与回读不相等，不足以判定模拟增益实际为请求的十倍，也不能证明整条图像链的增益都在最低值。

代码约1171～1204行。来源副本：`/workspace/project\outputs\cam2-live-fast-20261121\ivps-source\camera.cpp`，SHA256 `67970dfaffaabcec3ddc8c7687114180219aaaa1671c9f8459b36f707011e80e`；当时记录的upstream-head为83f8b8d456813932526601a40757bdafe452e718。这是已有SDK源码快照，不是本轮从板端二进制反汇编核实的实现。

官方说明：[Camera usage / Set Gain](https://wiki.sipeed.com/maixpy/doc/en/vision/camera.html)要求自定义gain在手动曝光模式生效，但公开Python接口说明不足以证明每一级增益的实际值或手动参数选择模式。

## 合理怀疑与不能下定论的部分

可能存在未被目前setter明确重置的总增益、ISP或数字增益，或手动参数选择模式使写nAGain与实际生效通路不一致。也可能nSysTotalGain回读属于配置/保留字段，不能直接当作当前实测总增益。仅依据10568和高光饱和不能区分这些情况。

当前只能确定“各级增益未被完整核验”，尚不能确认增益过高就是白槽/高光连接的根因。高反射背景、亮斑拓扑、ISP和曝光也均可能参与。AI ISP关闭不等于所有传统ISP增益均为1。

## 下一步

在固定曝光2500µs与固定场景下，先通过设备对应的AX ISP头文件和只读接口核对：AE启用状态、手动增益选择模式、模拟增益、传感器/用户数字增益、ISP增益和总增益配置及实测反馈（以实际SDK可提供字段为准）。确认单位、有效字段与最低支持值之后，才做逐级固定增益对照；同时保留亮斑面积、槽面饱和及缺测原图。不要先将gain(1024)直接标成“全链路最低增益已验证”。

本轮没有新增生产代码或自动执行上述实机诊断。

## 后续板端分级确认

已通过匹配版本原生GetAeParam/GetAeStatus连续12次读取，确认模拟与传感器数字增益均1×，ISP与系统总增益均10.3203125×，AE关闭。详见[板端增益确认](CAM2_GAIN_READBACK_20261206.md)。上文“尚不能确认”属于读取前的证据边界；当前额外ISP放大已经由运行状态接口确认，尚未做降到1×的图像对照。
