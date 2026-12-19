# CAM2增益分级回读确认（2026-12-06）

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

用户授权继续核对增益。本轮确认App上一段采集已结束后，暂时退出空闲UI，按现行2500µs、gain请求1024、原生60配置独占打开相机；未做增益阶梯或新增ISP增益覆盖，未控制电机。结束关闭相机、恢复AI ISP及launcher，settings和last-run逐字节未变。

## 直接读数

匹配头文件的原生探针调用GetAeParam、GetAeStatus、GetAeHwLimit，连续读取12次。每次API返回0，参数及运行状态的增益/曝光字段一致。结果如下：

| 项目 | 配置字段 | 运行状态字段 | 倍数或意义 |
| --- | ---: | ---: | --- |
| AE nEnable | 0 | — | 已关闭 |
| 模拟增益 nAGain | 1024 | 1024 | 1× |
| 传感器数字增益 nDgain | 1024 | 1024 | 1× |
| ISP数字增益 nIspGain | 10568 | 10568 | **10.3203125×** |
| 传感器总模拟增益 nSnsTotalAGain | 1024 | 1024 | 1× |
| 系统总增益 nSysTotalGain | 10568 | 10568 | **10.3203125×** |
| 曝光 nShutter | 2459µs | 2459µs | 请求2500µs |

硬件限值回读模拟、传感器数字和ISP增益最低值均为1024；ISP最大值1048575。gain_mode=0，头文件定义为AGain_Only；本轮没有使用它推断手动参数选择器或直接修改模式。AE状态fps字段61440为60×1024，另与实际构造60FPS口径一致。

**当前10.32×总增益确实来自ISP数字增益，而不是模拟增益十倍。** 这解决了此前“gain请求1024、getter返回10568”的读写字段差异疑问。AI ISP开关为0并不等于传统ISP的数字增益也为1。

## 证据可信范围

- 从Sipeed官方MaixCDK固定commit下载SDK头文件，schema为AX620E_ISP_V4.0.39，与板端/proc/ax_proc/isp/info的版本一致。来源：[AX ISP 3A类型定义](https://github.com/sipeed/MaixCDK/blob/83f8b8d456813932526601a40757bdafe452e718/components/3rd_party/maixcam2_msp/msp/out/arm64_glibc/include/ax_isp_3a_struct.h)。
- 由板端g++编译真实C结构体访问器，未用猜测的ctypes布局。GetAeParam结构13728字节、GetAeStatus结构152字节、HwLimit结构184字节，三者尾部哨兵全部完整。
- 运行状态与配置重复12次一致，shutter=2459及系统总增益10568还分别与Maix曝光/getter回读交叉一致。寄存器级模拟/数字ADC物理增益未独立测量，结论依据厂家ISP的配置与状态接口。
- 本地旧SDK源码显示gain(value)只写nAGain，getter取nSysTotalGain。当前初始化确实没有显式将ISP增益降为1；但本轮未追踪10568最初来自哪次自动曝光或ISP配置，不能把来源猜测当作事实。

## 意义与下一步

10.32×数字放大是持续饱和和亮区扩张的重要嫌疑，值得优先进行ISP=1×的受控对照。现在仍没有做该写入，不能说已消除白槽连接、噪声或丢锁，也不能把所有异常都归因于这个增益。

下一步固定相机、球、补光和曝光2500µs，分别保持现状和明确设ISP增益1×，读取配置及运行状态验证是否生效，再比较白槽饱和、主斑面积、对比度和完整原图。降低增益后现有240/245/mean_excess=12门限可能需要复核；不要在同一对照中悄悄同时修改这些门限。原模型、算法和内参未改。

本轮所谓只读探针指新增原生代码只调用三个Get接口；打开相机时仍执行原采集适配器的正常初始化（设置与现行相同的Manual、曝光2500、analog gain=1024），没有额外覆盖ISP或传感器数字增益。这不是“完全不写硬件寄存器”的诊断。

## 清理与复现

camera_closed=true、aiisp_restored=true；launcher.service恢复active/running；settings_unchanged和last_run_unchanged均为true，无新正式采集会话、无电机动作。读数期间另存两个ROI原始帧作诊断，不冒充用户30秒素材。

证据目录：`/workspace/project\outputs\cam2-gain-readonly-20261206-e5f2b31c`。包括gain_read.cpp、官方include/、编译结果及schema来源、read_gain_camera.py、run_readonly.py、gain-read-result.json、completed.json、analysis.json。原生探针只解析Get接口；没有增加生产App或算法改动。

## 后续受控增益对照

已按用户授权完成[同曝光ISP增益A-B-A对照](CAM2_ISP_GAIN_AB_20261206.md)。1×将参考区域完全饱和比例由约75.6%降至0.01%；原门限只检出34/39张静态保存样本，平均亮度门限需随低增益配置复核。试验后恢复原增益，未更新正式App默认。
