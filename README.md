# AIM-CAM2

钢球视觉观测技术储备：主动高光定位、异步YOLO区域辅助、USB带时间戳输出，以及PC/Jetson侧的离轴角、位置和速度候选解算。

这是经过隐私清理的独立公开源码快照。原始研究仓库及历史提交保持私有；本仓库不含个人工作目录、真实局域网/Tailscale地址、设备启动标识、登录凭据、原始录像、私聊附件、训练权重或厂商运行库。部分只显示球与槽的实拍裁切及统计图经人工检查后保留。

## 从哪里开始

- [视觉证据补充](v2/docs/VISUAL_EVIDENCE_SUPPLEMENT_20261219.md)：人工外缘与伪圆、成像增益、角度标定、端点一致性和600秒延迟分布。涉及屏幕/现场的原图不公开。
- [项目总结](v2/docs/PROJECT_SUMMARY_20261211.md)、[CAM2调试经验集](v2/docs/CAM2_DEBUGGING_COOKBOOK_20261211.md)、[实验报告内容稿](v2/docs/ELECTRONIC_SYSTEMS_EXPERIMENT_REPORT_DRAFT_20261211.md)。
- [CAM2高光并行App](v2/maixcam2_parallel_glint_app/README.md)：最后已知研究版v0.3.2，源码/打包入口保留；模型和ARM依赖需自行准备。
- [PC/Jetson接收解算App](jetson_app/README.md)：标准库离线演示及AIMO v1接收，不发送电机运动命令。
- [公开范围与复现说明](PUBLICATION.md)、[第三方来源说明](THIRD_PARTY_NOTICES.md)。

## 算法结构

CAM2当前帧 → 局部高光搜索 → 当前高光像素/状态输出；后台YOLO在NPU异步处理，局部失败时用近期粗框重新搜索当前图像。接收端恢复观察射线与有符号离轴角，并按槽角与几何生成运动学候选。

原始高光不等于球心投影；候选可用率不等于定位正确率。标定内部残差、CAD端点残差与物理绝对精度分开记录，详见证据补充第7节。600秒记录包含长尾及序号缺口，不承诺硬实时最坏界。

## 离线使用

Jetson接收App的模拟演示只用Python标准库，不需要CAM2或电机：

```sh
cd jetson_app
python app.py --verify
python -m unittest discover -s tests -v
python app.py --demo --no-browser
```

其他PC视觉工具按`requirements.txt`安装依赖；训练、CUDA、MaixPy、NPU编译工具链分别配置。USB默认示例`10.6.100.1`是CAM2通用网络设置；其他设备地址已改成RFC 5737示例地址，不能直接连接真实设备。安装标定、曝光、增益、ROI和中心线先验需要按现场重新确认。

## 版本与使用范围

源码快照没有复制私有Git历史。历史报告的日期、实验结果及版本名用于追溯；路径和标识已被净化，原封存包哈希不能拿来校验净化后的文件。公开文件身份见`PUBLIC_SOURCE_MANIFEST.json`。

本次公开不新增或追溯授予开源许可证。第三方库、数据集和模型遵循各自许可；权重、SDK二进制和第三方原始素材不在本仓库分发。
