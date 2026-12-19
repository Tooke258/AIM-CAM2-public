# CAM2可配置ROI v0.5.0

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

部署结果：v0.5.0已通过官方app_store_cli安装，37项文件哈希匹配，配置页home首屏提交成功；settings/last-run哈希保持不变，旧版备份/root/aim-configurable-roi-20261126/before-v050-1795672201568573610.tar.gz并下载PC BASE/cam2-configurable-roi-20261126/rollback-v044.tar.gz。ZIP SHA256 9a9169956e5fbf478d51b697e80ceb6a18af933c012601608a086e877ea6ca16。只安装/核对文件/打开配置页，未启动新采集或测量新ROI性能。证据data/cam2-configurable-roi-20261126/deployment.json、package-integrity.json。

用户结束v0.4.4采集后提出ROI应可变。已完成的旧会话20261126T053622Z-495ae932正常60秒/1801帧结束，ROI预览60张全部写出、无UI/App错误、AI ISP恢复成功；1796帧有亮斑、1797帧关联，含1 LOST/3 COAST，不能把“流程/显示正常”写成没有缺测。只读核对，未由agent另开采集。

## 配置与生效

v0.5.0提供手动ROI设置，主页ROI入口取代重复的监听地址/端口快捷编辑（地址/端口仍在OUTPUT页）。X/Y/W/H可输入并校验，附1920×1080比例位置示意图及基线/居中/全画幅预设，SAVE或START持久化。该轮START时冻结ROI，下一轮应用修改，不对正在使用的共享槽热改尺寸。

几何统一定义在roi_geometry.py：默认400,460,1300,260；源大小1920×1080；X/Y/W/H均为偶数整数，宽高最小64、矩形不得越界。旧配置从DEFAULTS补齐4个roi字段。内层scene gate按旧基线40/20/10/10像素边距的相对比例同步缩放，默认精确恢复440,480,1690,710，运行预览的紫框表示该门控区域。

## 算法和缓冲区

- 两个共享槽按W×H动态分配，NV21每槽W×H×1.5，BGR每槽W×H×3；producer和consumer使用同一冻结配置。裁切起点作用于Y平面及交错VU平面，不只更新显示。
- 1300×260原生NN输入快路径不变，移动ROI起点仍用它。现有so中tile函数只支持这个尺寸，局部BGR crop函数本来就支持任意合法尺寸；不伪称so能直接做任意tile，也没有重编译/替换已固定哈希的二进制。
- 非基线尺寸复用OpenCV NV21→BGR及ReusableYoloInput，使用稳定的预分配RGB输入和BGR临时区，仍给NPU同一块320×320 RGB缓冲。summary记录nn_preprocessing为native_1300x260或opencv_variable_roi。原生局部亮斑转换按实际源宽高检查，不再用1300/260边界误裁。
- YOLO逆映射同时处理水平/垂直padding，并使用实际取整后的resize宽高比例；竖长ROI不能继续假设横向无padding。原始亮斑/YOLO框恢复到全图坐标后再关联和输出。
- 固定几何的直接IVPS研究桥仍硬编码原裁切，因此自定义ROI配合--ivps-library会明确失败；SDK入口和当前App走动态ROI路径。

尺寸变化会改变NN里的球直径及背景占比，扩大ROI还增加内存流量/CPU转换，不能从基线30FPS记录推导任意尺寸仍满足同等精度或延迟。本次不改置信度、运动门限、亮斑参数，不训练新模型，不输出未经标定的球心或α。

## 预览与回放

实时预览仍600×120画布；保存诊断缩略图仍650×130画布，按ROI宽高比缩放并留黑边。metadata记录image_rect和source_crop_xywh，框/亮斑标记映射到实际图像区域。旧预览没有image_rect时按旧整画布解释，默认5:1基线不变；最后ROI回放采用该帧元数据，而不是当前设置页的新ROI。

PC materialize_continuous_capture、render_live_glint、render_gc_latency已同步使用ROI和image_rect，不将非5:1画面拉伸后再用错误标尺叠加。显示预览与诊断保存采样仍独立、均不代表相机曝光时间。没有新增全视野取景或触屏拖动自动追踪。

## USB兼容与记录

AIMO v1 FRAME仍96字节，u/v仍是1920×1080全图坐标，mode_id=1表示当前SDK全图来源/坐标和读帧时间语义，不再把ROI视为固定字面值。HELLO.pixel.roi_xywh以当前实际配置为准；scale_xy仍1,1，下游不能二次加偏移。之前文档中固定ROI示例是旧基线值，不应作为未来接收端的硬编码。α/球心/曝光时间有效位仍false。

session.json增加roi_xywh，summary.fixture/ready记录ROI、scene gate与预处理后端，原图形状和预览布局记录实际几何。ROI改变后重新建立每轮跟踪器，不能跨会话拼接为同一连续轨迹。

本轮验证范围是源码审阅、静态语法及安装包文件完整性；用户已有“不做测试”约定，未启动新单元/回放/相机/性能测试。旧v0.4.4的用户采集不能替代v0.5.0或新ROI尺寸验证。原有双核分工、补光、异常记录与输出流控保留。
