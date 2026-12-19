# 独立「AIM 高光并行」优化基线 v0.1.0

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

2026-12-02，按用户要求把高光主跟踪＋并行NPU封装成独立CAM2 App，并继承现有跟踪UI。已打包、安装和离线验证，旧App保留。此版本是后续优化的功能基线，最大延迟33.3ms尚未验收，不将之前独立回放的54.5%收益作为本App的最终性能指标。

## 独立边界和功能

App ID `aim_glint_parallel`，中文名「AIM 高光并行」，版本0.1.0。配置/last-run/会话保存在自己的share目录。首次安装只复制一次原跟踪settings，此后互不同步、不写回原设置。

复用原UI源码，保留ROI编辑（含1920宽）、暗屏/数字/ROI预览、即时手动补光、START/STOP、时长到无限、USB TCP配置和结果摘要。新入口不自动开始采集；本轮没有启动触屏UI或相机。两款跟踪App与现有素材采集共用旧采集锁，独立App另保留自己的锁。

主要源码：独立入口[main.py](../maixcam2_parallel_glint_app/main.py)、流水线[parallel_glint_pipeline.py](../tools/parallel_glint_pipeline.py)、运行时[parallel_glint_runtime.py](../tools/parallel_glint_runtime.py)、打包器[prepare_parallel_glint_app.py](../tools/prepare_parallel_glint_app.py)。使用说明见[README](../maixcam2_parallel_glint_app/README.md)。

## 继承的优化及架构变化

CPU1独占摄像头读取、自有NV21 ROI、高光主跟踪及结果投递；CPU0独占NPU准备/推理/解码。当前图成功时不等NPU；旧框仅提示有限区域，当前像素通过后才输出。有限容量共享槽保留所有权保护，后台只留最新结果，不能把历史点当当前测量。

从旧框架复用`prepare_collection`、`CaptureGcWindow`、`NiceScope`和线程清单：连续采集冻结启动对象，保持新对象自动GC；有限模式沿用周期GC延后；异常退出也恢复。CPU0 nice仍由继承的UI配置决定，并非默认强制提高优先级。主/NPU各记录一份runtime JSON，含线程亲和性、策略/nice、GC配置与事件和恢复状态。

SDK/ISP线程的初始化归属因摄像头转至CPU1而改变，因此只是继承优化机制，尚不能断言旧1300路径调度收益全部保留。硬件前级裁切未接入，当前仍是1920×1080读入后软件ROI；1300和1920前处理入口保留原生分支。

结果复用AIMO v1，输出原始高光全图u/v；稳定高光状态映射已有FINE，明确当前高光组件可以建立CURRENT_ASSOCIATION，粗框和YOLO置信度为空时不伪造。旧协议处理没有该显式字段的原路径保持原语义。

原App源码仅做共享入口可配置、UI标题可配置及参数解析提取；未部署这些改动到原App。修复连续日志PC物化器遗留memmap视图，以便Windows完成关闭；原物化测试补齐现有ROI元数据合同。92项测试覆盖继承App参数、ROI/输出、GC异常恢复、并行所有权/提示、真实socket同步与回放。

## 安装与离线集成检查

- 官方`maixtool release`安装包：`/workspace/project/outputs/cam2-parallel-glint-app-20261202/staging/dist/aim_glint_parallel_v0.1.0.zip`。
- ZIP SHA256：`b8a9b4e0a6563c8630c9e4b5d707a02ffab10201068ab4bf1351293053cf4391`；2352945字节；manifest45项。原模型/原生库SHA与既有基线一致。
- 已通过`app_store_cli install`安装到新身份。实际`main.py --probe`校验45项成功，没有打开显示或摄像头。
- 原跟踪37项、素材采集15项、取景10项及旧settings/last-run均保持哈希；新settings只做首次复制。
- 运行安装包中的实际流水线，注入同批433张保存NV21，保留历史间隔并重设回放时间原点，不调用Camera/Display/补光。433/433当前点，与此前并行a结果最大差0px。没有人工真值资格推论。
- 真NPU处理433份，0输入忙丢弃、0错误、0强停；主路局部失败时使用6次提示。输入/输出索引配对验证通过。两进程GC freeze结束均回到0，nice恢复；AIISP由临时0恢复原1；新App设置字节不变、原App配置/文件复核不变。

集成检查未建立共同12帧READY计时屏障，加入了真实日志/状态发布且桌面daemon未暂停；source_age使用历史SDK时间重设到回放时钟，并不是实际camera.read事件。其直方图含启动全走廊及追赶，max121.923ms已原样保留，**不能与上一轮纯算法表直接比较，也不作33.3ms通过结论**。完整原始结果和运行时日志保存在outputs下`board-evidence/replay-integration/`，不是把首帧从验收中静默删除。

## 仍待验证与下一步

此版先冻结为独立功能起点，不改检测阈值、恢复余量或搜索策略来追求好看的耗时。下一步在此App实际运行时下重做同帧、同ROI、共同预热的延迟基准，优先压MAX和超33.3ms次数；1300×260/1920×260分别成组。之后再安排用户就绪的实时采集、UI和USB整链测试。

未验收新App的实时相机/触屏操作、长期无限运行/日志轮转、60FPS、自动时钟校准，以及新样本身份正确率。高光相对球心补偿、当前焦点有效内参和曝光时间戳不因打包而获得资格。已冻结旧App仍是可回退路线，本App独立存在。
