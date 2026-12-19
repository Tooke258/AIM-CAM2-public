# 俯视相机下的高度与尺寸变化测试

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

## 坐标与投影约定

本次按用户约定，将世界Y轴定义为竖直向上，相机光轴垂直向下。相机高度H，球心高度Y，球心的相机光轴距离为 `Zc = H - Y`。世界X为运动平面内的水平方向。该垂直运动平面通过相机光轴，因此理想投影的图像纵坐标v保持在主点附近。

**世界Y高度不是图像纵坐标v。** 纯高度运动可以让图像圆心不动而半径改变；横向位置X和深度同时变化时，图像横坐标也必须按透视关系变化。

本测试采用圆形小目标近似：

```
u = cx + fx * X / Zc
v = cy
r = fx * D / (2 * Zc)        # 此处假设fx=fy
Y = H - Zc
```

相机中心的针孔投影依据：[OpenCV 相机模型](https://docs.opencv.org/4.13.0/d9/d0c/group__calib3d.html)。半径公式是本测试的圆形小目标近似，不是任意离轴位置下真实球体轮廓的精确模型。后续若要求高精度高度测量，需要评估真实球体的投影、镜头畸变、焦距/球径误差、曝光和遮挡，不应把圆模型的合成误差直接当作实物精度。

示例参数为800×600、30 FPS，fx=fy=800 px，主点(400,300)，H=0.9 m，球径D=40 mm。全部是测试占位参数，不是OV2640实测值。

## 素材与独立真值

`tools/make_scale_fixtures.py`生成4组8秒视频及逐帧CSV：

1. gentle_height：只有较慢高度变化，图像圆心基本固定。
2. rapid_height：只有较快高度变化，图像圆心基本固定。
3. height_and_lateral：高度与横移同时变化，图像位置与半径按同一投影模型生成。
4. height_with_arcs：在第3种运动上加入180/120/90/60/45/30°旋转圆弧遮挡，然后恢复完整轮廓。

较快场景Zc约0.44～0.76 m、Y约0.14～0.46 m，半径约21.05～36.36 px。目标纹理使用物体归一化坐标绘制，纹理随目标尺寸一起缩放；做了亚像素覆盖采样、RGB565色阶量化和视频编码，尚未建模真实传感器噪声、离焦和滚动快门。

真值包含图像中心及一二阶导数、半径/半径变化率/半径加速度、世界X/Y、光轴距离、下一帧图像中心和半径。投影导数另用有限差分验证。跟踪器不读取真值。

## 可选的自适应半径模式

默认 `slow` 保留此前针对轻微远近运动的半径先验。新增 `adaptive`：

- 半径变化率的初始方差放宽，半径过程模型允许更明显的加减速。
- 仍是原8维状态，没有直接把已知真值高度塞进滤波器。
- 几何信息矩阵条件数超过300时，拒绝作为当前轮廓观测；这是变化尺寸模式的保守实验门限，尚不是实物标定的置信保证。
- 拒绝时沿用预测/失锁状态；不能把短弧的强半径先验当作可靠的深度观测。

CSV新增 `radius_rate_px_s` 和 `radius_sigma_px`，summary记录 `radius_dynamics`。本轮没有增加运行时的深度或世界高度输出。测试器会离线计算 `Z_est=fx*D/(2*r_est)` 作为模型诊断，并明确它使用合成场景的已知参数。

## 运行

项目根目录执行：

```powershell
# 已提供的高度+横移示例。必须关闭此前固定深度平面换算。
.\run-v2.ps1 -InputVideo '.\v2\assets\scale\height_and_lateral.mp4' `
  -RadiusDynamics adaptive -PixelOnly -OutputDir '.\v2\results\scale-demo'

# 重新生成并评估
python v2/tools/make_scale_fixtures.py --output v2/results/scale-fixtures
python v2/tools/benchmark_scale.py --fixtures v2/results/scale-fixtures --output v2/results/scale-benchmark --radius-dynamics adaptive
python v2/tools/verify_scale_benchmark.py v2/results/scale-benchmark/scale-benchmark.json
python v2/tests/test_scale_projection.py
```

独立V2包使用 `run.ps1`，其余路径删除v2前缀。原生参数为 `--radius-dynamics slow|adaptive`，默认仍为slow。

这类向下观察垂直运动平面的场景不能套用原默认的固定深度平面配置。图像中心加投影尺寸提供了额外信息，后续须用专门的相机/球体几何模型做物理状态转换。`-PixelOnly`不表示原始像素算法不支持缩放，而是避免使用不适用的米制换算。

## 验收口径与边界

分别评估圆心误差、半径误差、半径变化率误差、观测率、接受但错误的帧，以及软件延迟。缺失观测不计入半径p95，必须同时看覆盖率。尺寸变化与遮挡同时发生时，以明确失效为可接受结果，不能只提高接受率。

当前4组素材是理想化投影测试。完整轮廓的良好结果不意味着任意圆弧可以恢复高度，已知球径也不能单独消除半径/圆心耦合。真实高度速度与加速度估计尚未完成。
