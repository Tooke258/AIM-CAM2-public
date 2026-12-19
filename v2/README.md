# AIM-JETSON V2 GPU 圆弧跟踪原型

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

2026-11-18 当前 CAM2 实拍工况：用户决定后续统一使用**白槽 + 标称直径 10 mm 钢球**。新采样、适配和验收以白槽为主，已有黑槽数据保留为困难样本。当前 CAM2 路径为 YOLO 粗检与原生灰度细化，独立于下述历史 CUDA 入口；首次捕获、重捕获和动态跟踪仍待完善。见[实拍对照与工况决定](docs/CAM2_BLACK_WHITE_TROUGH_20261118.md)。

[研究节点与后续验收](docs/RESEARCH_MILESTONES.md)记录了用户发现“稳定伪圆错锁”的关键认识变化。下一项优先工作是建立可审核的真实外缘参考集及独立尺度基线，再检验正确外缘接受与伪圆拒绝；连续性指标不能替代边界身份验收。

已整理[32 帧真实外缘审核集](docs/CAM2_OUTER_EDGE_REVIEW_20261118.md)：建表/验证各 16 帧。2026-11-19 已导入用户全部审核，27 张清楚图完成手动拟合，其中 9 张建表图有可用槽宽；[首轮尺度引导检查](docs/CAM2_REVIEWED_SCALE_20261119.md)在 16 个验证样本输出 5 个试验候选，与手动中心距离 P95 1.98 px，槽边缺测仍明显。34 项相关检查通过；这不是绝对精度验收，正式尺度资格仍未启用。

后续[槽体参考覆盖改进](docs/CAM2_TROUGH_COVERAGE_20261119.md)按原图定位笔尖连通、参考窗截断和槽体位置变化，改用按列曲线支持。验证侧槽宽可用 9→15/16，尺度引导候选 5→7；第 5 段完整 1022 帧中槽边几何输出 297→1002，候选 743。39 项检查通过；候选身份、物理精度和实时预算仍未验收，新增样本没有形成圆心精度提升结论。

用户复核上述最新版完整回放后表示未见伪圆错锁，已记为[本段回放的身份复核基线](docs/CAM2_IDENTITY_REVIEW_AND_DROPOUTS_20261119.md)。缺测审计发现多数片段仅一两帧；48 帧粗检拒绝均为多候选，另有 65 帧受建表图像位置覆盖限制。后续优先处理槽体相对覆盖和候选关联，保留当前身份效果作回归，尚不宣称跨场景零误锁或物理精度通过。

白槽中心已衔接[空间位置离线接口](docs/CAM2_WHITE_SPATIAL_20261118.md)，采用去畸变视线与球心运动线求交，并提供旋转槽上的三维速度/加速度转换。当前水平槽按固定零角准备；14 cm 槽底至外壳距离只作参考，真实内参和安装几何未填入，因此实拍米制坐标仍明确无效。PC 和 CAM2 数值验证各 21 项通过。

新增[实拍运动片视线角回放](docs/CAM2_VIDEO_BEARING_20261118.md)：678 帧按原始 PTS 输出水平有符号角、垂直角和光轴总夹角，区分 292 帧细化候选、349 帧仅粗框估算及 37 帧缺测。当前采用未标定 FOV 假设，全部角度仍非验收测量；动态细化覆盖不足已记录，不沿用静态重复性结论。

后续[分层边缘恢复实验](docs/CAM2_BOUNDARY_RECOVERY_20261118.md)在同片提供 483/678 个细化输出，其中 182 个明确标为恢复候选；既有三组静态仍为 60/60，恢复状态与圆形状态隔离。新增椭圆与角向信息检查，PC/CAM2 各 11 项检查通过；板端 Python 恢复仍有显著耗时和接受差异，未替换已安装应用，也没有绝对圆心精度提升结论。

新增四段实拍的[反射伪圆与边界延续实验](docs/CAM2_BOUNDARY_FAMILY_20261118.md)：用户复核指出新方案稳定锁住伪圆，因此候选输出率增加、半径突跳减少不构成改善成功的证据。该实验和静态退步保留为失败分析；后续加入[独立槽宽参考与尺度门限](docs/CAM2_TROUGH_SCALE_REFERENCE_20261118.md)，记录槽外宽 18 mm、内凹圆弧半径 6.3 mm。当前仍缺合格外缘基线，尺度通过不自动认定圆心或米制位置有效。

便于人眼复核的[六段中文同帧对照视频](docs/CAM2_COMPARISON_VIDEOS_20261118.md)已导出：四段完整原速片、重点合集与四分之一速细节；左旧方案、右边界延续，叠加独立槽宽与候选尺寸比。保留原始不等间隔时间，导出后逐帧核对帧数和 PTS；未设未标定的尺度接受线。

展示界面的实现范围、数据合同及验收回放见[前端开发交接](docs/FRONTEND_HANDOFF.md)。

2026-11-04研发主线切换为主动双高光定位，独立入口为`ball_tracker_glint`。新增`--track-rig`＋`--encoder`轨道模式，原生读取有符号编码器快照，解算α/θ位置、沿槽速度/加速度与下一帧预测。E6B2 1000P/R、A/B两相、1:1直连已记录，四倍频名义0.09°/计数；细节与120帧验证见[docs/ENCODER_AND_NATIVE_RAIL.md](docs/ENCODER_AND_NATIVE_RAIL.md)。真实硬件、动态倾角和控制精度仍待验收。原自由XYZ原型、96段历史回放见[docs/ACTIVE_GLINT_LOCALIZATION.md](docs/ACTIVE_GLINT_LOCALIZATION.md)。

与旧边缘方案的同输入比较见 [docs/EDGE_GLINT_COMPARISON.md](docs/EDGE_GLINT_COMPARISON.md)：修复后的单条45°合成轨迹及7个相关输入版本上，新方案有效观测840/840；旧默认无有效观测，因此全局精度提升比例未定义。旧多候选也有效的35帧上，双方使用同一轨道几何，平均位置误差降低93.66%。这些数值使用精确预设标定，不代表实物精度。

新增`--encoder-index`显式Z参考模式，锁存索引计数而不反复清零；等待回零时像素跟踪与米制有效性分开。9项CTest及5次原生故障/兼容回放通过。滤波噪声和响应的测量级扫描显示，低噪参数可能带来滞后和真实运动误拒绝，默认q=0.05保留，见[docs/Z_INDEX_AND_RESPONSE.md](docs/Z_INDEX_AND_RESPONSE.md)。 目标点附近衰减振荡与停稳判据见[速度估计与振荡收敛](docs/CONVERGENCE_VELOCITY.md)。

新增可选 `--rail-recovery`：连续漏检后根据有效倾角重投影整段滑槽，批量搜索双高光；仅在连续两帧有唯一匹配时恢复观测。见[脱锁恢复与对照回放](docs/RAIL_GLINT_RECOVERY.md)。

新增可选 `--outline-fallback`：双高光暂失时，以沿槽轮廓观测补位；独立标记观测来源，不能单独维持状态有效性。见[整圈轮廓与重搜复核](docs/FULL_OUTLINE.md)。

`--outline-standalone` 可在没有亮斑时独立建立和维持轨迹；`--glint-color green` 在 CUDA 亮斑提取中使用绿色优势。详见[独立轮廓兜底与绿色亮斑](docs/STANDALONE_OUTLINE_AND_GREEN.md)。

本机已实际构建并验证 OpenCV 4.13.0 CUDA 版，安装在 `E:\opencv-cuda-4.13.0`。它与原有 CPU OpenCV 独立。本目录是 V2；项目根目录的原 V1 继续保留。

开发分支新增近距离离轴球体实验程序ball_tracker_sphere，独立于默认V2入口。镜头规格参考、精确球体轮廓、六维物理状态及复现见[docs/OFF_AXIS_SPHERE.md](docs/OFF_AXIS_SPHERE.md)。真实镜头FOV轴类型和内参尚未标定，合成60°水平视场不是实物内参。

Git基础版不保存大型生成素材或本机二进制。首次检出先构建，再从仓库根目录执行 `python v2/tools/prepare_fixtures.py --opencv E:/opencv-cuda-4.13.0`。完整验证入口为 `python v2/tools/validate_baseline.py --opencv E:/opencv-cuda-4.13.0`，见仓库根目录BASELINE.md。

已加入带状态标记的占位参数运动学。`run.ps1` 默认加载 `configs/kinematics-placeholder-800x600.json`，输出示例米制位置、速度、方向、加速度和下一帧位置。参数说明与有效性见 [docs/KINEMATICS.md](docs/KINEMATICS.md)；仅需像素结果时使用 `-PixelOnly`。

已加入硬件时间戳CSV回放：`-TimestampCsv` 与 `-TimingProfile` 成对使用，运动状态按实际采集间隔更新，支持丢帧记录、64位计数和声明的参考行曝光偏移。当前模块引脚说明、数据格式、使用方法及限制见 [docs/CAPTURE_TIMING.md](docs/CAPTURE_TIMING.md)。示例100 MHz为FPGA计数器占位值，不是模块24 MHz XCLK。

跟踪率、准确观测率、导数/预测误差、重捕获和分项软件延迟评估见 [docs/TRACKING_BENCHMARK.md](docs/TRACKING_BENCHMARK.md)，最新结果见 [docs/TRACKING_VALIDATION.md](docs/TRACKING_VALIDATION.md)。每次回放新增latency.csv及summary.latency；PC软件耗时与真实采集到结果延迟分别统计。

已加入俯视相机下的高度/尺寸变化素材与可选自适应半径模式，见 [docs/SCALE_TRACKING.md](docs/SCALE_TRACKING.md)。示例使用 `-RadiusDynamics adaptive -PixelOnly`，避免将高度变化视频套入默认固定深度平面换算；默认半径模式仍为slow。

## 运行

```powershell
# 回放逐渐遮挡的视频：完整圆→180/120/90/60/45/30°圆弧→完整圆
.\run.ps1

# 指定视频
.\run.ps1 -InputVideo 'D:\videos\ball.mp4' -OutputDir '.\results\ball'

# 加载真实相机标定；此路径应指向对应相机和分辨率的文件
.\run.ps1 -InputVideo 'D:\videos\ball.mp4' -Calibration 'D:\calibration\camera.yaml'

# 选择初始圆心和像素半径，坐标属于原图或校正图，取决于是否加载标定
.\run.ps1 -Seed 400,300,28

# 重新构建本机 x64/SM89 程序
.\build.ps1
```

结果包含 `track.csv`、`summary.json`、带标记的 `annotated.avi` 和抽样 PNG。绿色点表示本帧提取的边缘，绿色圆是约束下的估计轮廓；黄色是状态后验圆心，紫色是下一帧采集位置预测。短弧圆心可能受半径和运动先验明显影响，不能把它当作独立无偏测量。

默认初始化选择首帧完整明亮圆形目标，也可指定 Seed。本版尚未验证“第一帧就只有很短圆弧”的初始化；已知位置/半径不能自动恢复被遮挡的外观模板。

## 实现范围

- 帧上传后，灰度、去畸变、Sobel 梯度、金字塔、模板缩放/匹配与径向边缘采样均在 GPU。
- 固定标定映射、初始模板与中间图常驻 GPU，复用锁页主机缓冲；每帧回传匹配峰和最多 128 个边缘点。初始化和可视化会另行下载图像。
- 8 维小状态（二维位置、速度、加速度、半径及半径变化率）在 CPU 更新。边缘几何约束和动态先验在一次鲁棒 MAP 更新中融合，没有把先验约束后的圆心再次当成独立测量。
- 基于正常方向、对比度和几何残差剔除边缘；输出弧角、内点、残差、数据条件数、先验主导标志和位置协方差。当前采用 Huber 鲁棒优化，尚未实现通用多目标 RANSAC 关联。
- 全模板分数低时仍尝试圆弧观测。无足够边缘时进入 prediction_only，随后 lost；完整轮廓回来时重新搜索并重置状态。
- 默认半径按轻微深度变化设置为缓慢变化；明显远近运动、低对比度或强模糊需要重新调参和验证。

这份代码的性能与精度见 `docs/V2_VALIDATION.md`。在本次半径约 28 px 的合成场景中，45°圆弧可持续更新，但误差已约 1 px；30°圆弧无法稳定连续观测。不能仅降低边缘数量门限来宣称支持更短圆弧。

## 标定文件

采用 OpenCV YAML，至少包含：

```yaml
%YAML:1.0
distortion_model: brown_conrady
image_width: 800
image_height: 600
camera_matrix: !!opencv-matrix
  rows: 3
  cols: 3
  dt: d
  data: [650, 0, 400, 0, 645, 300, 0, 0, 1]
distortion_coefficients: !!opencv-matrix
  rows: 1
  cols: 5
  dt: d
  data: [-0.3, 0.08, 0.001, -0.002, 0]
```

**以上数值仅为合成测试示例，不能用于真实相机。** `assets/synthetic-calibration.yaml` 同样仅用于合成视频。可选 `rectified_camera_matrix`，未提供时沿用原 K。本版保持整幅图尺寸，不进行自动裁切，分辨率不匹配明确报错，不自动缩放或忽略标定。鱼眼模型尚未实现。

无标定时像素状态属于 raw_pixels；有标定时属于 rectified_pixels。物理映射使用与处理图一致的内参，输出平面 XY。默认米制数据使用占位几何，标为 ASSUMED / PLACEHOLDER。视频预测时刻是当前时间 + 1/FPS；硬件时间回放使用配置中的名义帧周期作为预测跨度。相机曝光、焦距、球体投影、运动平面、真实距离和物理采集链仍需实测验证；参考行曝光偏移不能替代逐点滚动快门补偿。

## 测试

```powershell
python tools/run_v2_tests.py --opencv E:/opencv-cuda-4.13.0 --output results/regression
```

测试输入与真值在 assets。回放程序不读取真值，真值仅由测试脚本用于运行后评估。`arcs_rotating` 改变遮挡方向；`distorted.avi` 由已知镜头模型生成，分别运行不校正/校正分支。未校正分支使用原图坐标真值，校正分支使用校正图坐标真值，二者不混用。

测试覆盖完整轮廓、不同圆弧、短/长遮挡、重捕获、非零畸变校正与错误分辨率拒绝。尚未充分覆盖真实复杂背景、相似干扰物、反光、离焦、快速深度变化、任意遮挡物边缘及协方差可靠性；合成视频不能替代 OV2640 实拍验收。

## Orin Nano Super

PC 使用 `CMAKE_CUDA_ARCHITECTURES=89`。Orin Nano Super 使用 87，在与其 JetPack 匹配的 Linux/aarch64 环境重新构建，并指定板上的 CUDA OpenCV 安装路径：

```bash
cmake -S . -B build-orin -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=87 -DOpenCV_DIR=/path/to/cuda-opencv/lib/cmake/opencv4
cmake --build build-orin --parallel 4
```

用户报告板端环境为 JetPack 7.2.1、Jetson Linux 39.2.1、Ubuntu 24.04.4 LTS，见 [docs/JETSON_ENVIRONMENT.md](docs/JETSON_ENVIRONMENT.md)。实际依赖和兼容性、功耗模式及采集接口尚未实查。当前 V2 只接收解码后 BGR 视频，RGB565/FPGA 缓冲区接入、真正的零拷贝、实板性能及球体透视模型的实拍验收仍未完成。实验球体模型见 [docs/OFF_AXIS_SPHERE.md](docs/OFF_AXIS_SPHERE.md)，可选三维状态见 [docs/CAMERA_XYZ.md](docs/CAMERA_XYZ.md)。Windows 的 exe/DLL 不能直接移植到 Jetson。

## 分环节误差与改进基础

新增诊断和21场景压力测试见 [docs/STAGE_ERROR_STUDY.md](docs/STAGE_ERROR_STUDY.md)。通过`run-sphere.ps1 -Diagnostics`或原生`--diagnostics`记录模板峰、边缘和位置协方差，再进行事后逐帧拟合与误差归因。诊断不参与状态更新；完整原始结果在运行指定的输出目录生成。

Blender金属球、同侧照明与不透光滑槽素材的生成和真值接入见 [docs/BLENDER_TESTING.md](docs/BLENDER_TESTING.md)。该场景已暴露当前跟踪器在高光、阴影及混合亮暗轮廓下的失败；素材接入成功不代表金属球跟踪已通过。

槽色/照明27张单帧矩阵、偏振实测方案和有界多候选审核见 [docs/LIGHTING_CANDIDATE_STUDY.md](docs/LIGHTING_CANDIDATE_STUDY.md)。新增原生参数 `--edge-mode consensus` 仅供实验：每条射线最多8个候选、4096个球面假设；当前金属球精度未通过，默认仍为 `legacy`。本轮 Blender 场景没有模拟偏振。
