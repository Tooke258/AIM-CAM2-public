# 近距离离轴球体：实验模型

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

本实现位于开发分支dev/off-axis-sphere，独立程序为ball_tracker_sphere。既有ball_tracker_v2与v0.1.0-baseline标签保留。模型不把“镜头较近”处理成整幅图乘同一个修正系数。

后续更新：用户补充60°通常按对角视场理解，新的对角视场配置、示例和长跑任务见[ENDURANCE_STUDY.md](ENDURANCE_STUDY.md)。下文的水平60°是早一轮保留的合成实验条件，不作为真实镜头内参。

长跑之后新增可选的9维相机三维状态，用于减轻硬平面约束对安装误差和轻微离面运动的敏感性，见[CAMERA_XYZ.md](CAMERA_XYZ.md)。下文六维模型仍为默认路径。

## 用户提供的镜头参考

| 项目 | 规格图中的值 |
|---|---|
| EFL | 4.6 mm |
| BFL | 1.3 mm |
| FOV | 60°，未注明水平/垂直/对角 |
| F/N | 2.8 |
| TV distortion | ＜1% |
| Relative illumination | 54.34% |
| Lens construction | 4P |
| IR CUT | 650±10 nm @50% |

原始转录存于configs/lens-reference.json。EFL是毫米量，不等于像素焦距；还需要实际有效成像区域、缩放/裁剪配置才能换算。BFL不等于相机到小球的工作距离。TV distortion不是OpenCV径向或切向畸变系数，不能填成k1=-0.01。

60°的轴类型未定，因此本次合成测试显式假设水平60°、800×600、方形像素和居中主点，得到fx=fy≈692.82 px。此内参**不是由这颗真实镜头标定得到的**，也未把4.6 mm与未确认的传感器窗口强行组合。真实环境应优先使用相机标定K与畸变系数。

## 三个不同问题

1. 镜头畸变：由现有GPU remap依据标定文件校正。
2. 离轴透视：像素通过K反投影为不同方向的视线，光轴深度Zc与相机到球心的斜距L不同。
3. 球体轮廓：精确针孔投影一般为椭圆，椭圆中心与真实球心的投影不同；把轮廓中心直接当成球心会有偏差。

原平面换算本来就使用单应透视映射；新模型主要补足可变高度下的已知球体几何和球心投影偏移，不是把原有平面代码描述成正交投影。

依据：[OpenCV针孔模型与标定](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)、[球形目标的投影偏心研究](https://www.mdpi.com/2072-4292/13/16/3269)。本实现的方程和优化代码独立编写。

## 模型与状态

相机坐标中的球心为C，球半径为R，图像点对应未归一化视线q=K^-1[u,v,1]。轮廓点满足球面相切条件：

```
(C·q)^2 = (C·C - R^2) (q·q)
```

程序直接使用该条件的像素Sampson残差拟合轮廓，不先拟合圆再把圆心当成新的独立测量。已知运动平面写为C=O+ex*X+ey*Y，状态为[X,Y,VX,VY,AX,AY]，采用局部匀加速传播与鲁棒MAP联合更新。

相机垂直向下的示例中O=(0,0,0.6)，ex=(1,0,0)，ey=(0,0,-1)，Y沿指定参考系向上，Zc=0.6-Y。也支持通过三维O/ex/ey描述倾斜运动平面。它们均相对相机/载体标定参考系，不自动等于地面惯性系。

输出包括X/Y位置、速度、加速度、速度方向、下一名义采样时刻预测；相机坐标XYZ、光轴深度、斜距、离轴角；以及位置/速度/加速度条件标准差。标准差不包含镜头、球径、外参和曝光时刻误差，不能当成完整实物置信区间。

## 可观测性与限制

本轮主要验证完整轮廓。默认要求轮廓角度覆盖至少200°，同时检查内点比例、残差和信息条件数；180°半遮挡和完全遮挡会转入预测/失锁。不能把V2慢变半径模式的45°短弧能力迁移成新物理模型的保证。

需要完整首帧或显式Seed。模板匹配和边缘提取继续在CUDA上，六维小状态在CPU。模型需要真实球径、相机内参、畸变以及运动平面外参。当前示例均为占位/合成参数，尚未进行真实球体、离焦、反光、多个相似目标、明显离面运动和滚动快门验收。

现有时间戳接口已接入。预测仍面向名义下一帧，而非真实发布时间；逐轮廓点的曝光时间补偿尚未加入。

## 复现

项目根目录：

```powershell
.\build-v2.ps1
python v2/tools/make_sphere_fixtures.py --output v2/assets/sphere
.\v2\run-sphere.ps1 -InputVideo v2/assets/sphere/off_axis_height.mp4 `
  -Profile v2/assets/sphere/off_axis_height-profile.json

# 合成畸变分支，必须传对应标定
.\v2\run-sphere.ps1 -InputVideo v2/assets/sphere/off_axis_distorted.mp4 `
  -Profile v2/assets/sphere/off_axis_distorted-profile.json `
  -Calibration v2/assets/sphere/off_axis_distorted-calibration.yaml

python v2/tools/benchmark_sphere.py --fixtures v2/assets/sphere --output v2/results/sphere-benchmark
python v2/tools/verify_sphere_benchmark.py v2/results/sphere-benchmark/sphere-benchmark.json
python v2/tools/test_sphere_guards.py --fixtures v2/assets/sphere --output v2/results/sphere-guards
```

输出sphere_track.csv、sphere_model.json、原参数快照和summary.json。黄色标记是真实球心的估计投影，青色为轮廓椭圆中心，紫色为球心下一帧预测。参数文件默认placeholder，profile synthetic_only与实际时间戳的synthetic标记彼此独立。

## 测试设计

生成器用亚像素光线与三维球面求交绘制图像，拟合器使用相切锥残差，两者不共享一套二维圆轮廓生成公式。包括固定深度离轴扫动、离轴加升降、非零Brown-Conrady畸变、倾斜平面和遮挡。做了RGB565色阶量化；光照、球体纹理与真实传感器仍是简化模型。

畸变参数纯为合成测试，不是从TV畸变＜1%推导，也不宣称匹配实际镜头。另设不加载标定的对照，验证畸变校正不可被球体透视模型替代。圆形尺寸反演对照使用相同拟合椭圆的面积等效半径；不是旧跟踪器实测性能比较。
