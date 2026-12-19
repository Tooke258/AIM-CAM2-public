# CAM2 CPU 原生核

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

**2026-11-20新增独立数值库：**`ellipse_numerics.cpp`导出数值ABI 1，编译目标`aim_ellipse_numerics`；它与下述跟踪ABI 4是两个不同的库，不互相替代。迁移的是椭圆采样网格、梯度脊选择和点到椭圆残差；滤波、`remap`、AMS椭圆拟合和最终门限仍由原Python OpenCV执行。该库不链接OpenCV，避免CAM2系统开发库4.11与Python运行库4.12混用。已实际完成Windows x64及CAM2 aarch64编译，验证详见[伪圆延续报告的原生更新](../docs/CAM2_PSEUDO_CONTINUATION_20261120.md)。

```sh
g++ -O3 -std=c++17 -shared -fPIC -ffp-contract=off \
  ellipse_numerics.cpp -o libaim_ellipse_numerics.so
```

已有CMake构建目录也可`cmake --build BUILD_DIR --config Release --target aim_ellipse_numerics`。通过`ellipse_numerics_native.NativeEllipseNumerics`加载，再显式传给`refine_support_ellipse(..., numerics=backend)`或`PseudoBoundaryContinuation(..., numerics=backend)`。研究回放/条件测速支持`--numerics-library PATH`；未指定时原Python路径不变，库加载或ABI错误直接报错，无静默回退。图像及数组仅在调用期间借用，库不保留跨帧状态。CAM2 App尚未接入此库。

以下为此前整帧/圆形库的说明，历史ARM未验证状态不适用于上述新数值库：

当前为 C ABI 4：支持整帧一次调用的圆形/椭圆多种子细化、尺度与歧义检查，并保留独立圆形接口。它是 CPU 算法，不调用 NPU 或 CUDA；编译目标只需要 OpenCV core/imgproc。PC 使用已有 OpenCV 4.13 安装，其 CMake 包可能另外检测该安装自身的 CUDA 依赖，这不表示此核执行了 GPU 运算。

**已迁移：**25 个种子调度、径向采样、圆形迭代、椭圆回退、角向/几何信息检查、边界两侧对比度、局部槽宽求值、尺度包络、粗细位置关联及全局歧义检查。Python 仍负责提取独立槽边参考、图像/模型编排和离线显示。YOLO 仍单独由 CAM2 NPU 推理，PC 回测可读冻结粗检缓存。视线/空间/运动学模块不属于本次迁移范围。

```powershell
cmake -S v2/native -B BUILD_DIR -DOpenCV_DIR=OPENCV_INSTALL
cmake --build BUILD_DIR --config Release --parallel 4
ctest --test-dir BUILD_DIR -C Release --output-on-failure
```

Windows 输出 `Release/aim_tracking_cpu.dll`，Linux 通常为 `libaim_tracking_cpu.so`。此前完成Windows x64完整回归；2026-11-20已补CAM2 ARM编译及16张保存图小规模测速，见[ABI4报告首段](../docs/CAM2_NATIVE_FRAME_20261119.md)。这不代表完成板端整段回归或App部署。这个独立工程不需要构建旧 `v2/CMakeLists.txt` 的 CUDA 目标。

使用 `v2/tools/tracking_cpu_native.py` 的 `NativeTrackingFrame`，或在 `replay_trough_reference.py` 显式传 `--native-search-library LIBRARY`。若只测试圆形核，可用 `NativeTrackingCircle` 或 `--native-circle-library`，两种命令行后端互斥。Windows DLL 搜索目录用可重复的 `--native-dll-dir PATH` 指定，不修改系统 PATH。载入失败、ABI 不符和非法原生调用会报错，不悄悄退回 Python。没有指定库时继续使用 Python 基线。

原始灰度缓冲区只读；密集列、跨行有步长的 ROI 可直接传入，其他布局会在包装层转换为连续缓冲区。调用结束后结果已独立存储，没有保留图像或上一帧中心；没有当前支持时返回缺测。原生诊断没有复制 Python 的逐候选过程树，不能将空诊断列表解释为未执行拟合。

ABI 4 使用浮点坐标、差值形式的双线性梯度采样，避免直接复用 OpenCV 4 的 1/32 像素坐标表，也对齐了影响少数临界帧的插值运算顺序；NumPy 基线的 128 个角向单位向量由包装层传入。严格浮点编译选项关闭隐式融合，以减少额外平台差异，但并未承诺逐位相同或实机定位精度。旧 ABI 1/2/3 库不能当成本库使用。

公开 C++ 调用声明见 `tracking_cpu.h`。`AimFrameResult.code==1` 才有当前图像候选；其他代码的坐标不得作为观测，负数表示调用错误。候选为图像支持结果，不等于毫米测量已合格；Python 包装层始终保留 `measurement_valid=false`。它不是 RL 或 FPGA 的线缆协议。

本轮整帧回归见 [ABI 4 报告](../docs/CAM2_NATIVE_FRAME_20261119.md)；[ABI 3 阶段报告](../docs/CAM2_NATIVE_CPU_20261119.md)保留历史结果。CAM2 当前离线，已完成的是 Windows PC 验证；ARM 编译、板端完整帧龄和应用更新均未执行。

以后在已有 OpenCV 开发库的 Linux/CAM2 上，可使用上述独立 CMake 工程；若系统只提供头文件和库，没有 OpenCV CMake 包，也可按实际安装路径编译：

```sh
g++ -O3 -std=c++17 -shared -fPIC -ffp-contract=off \
  -DAIM_TRACKING_CPU_BUILD=1 -I/usr/include/opencv4 \
  circle_refiner.cpp search_core.cpp -L/usr/lib \
  -lopencv_imgproc -lopencv_core -o libaim_tracking_cpu.so
```

这条 Linux 命令尚未在本轮实机执行；不能用 PC DLL 或 PC 时间替代 ARM 验收。
