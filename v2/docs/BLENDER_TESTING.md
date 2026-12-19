# Blender素材生成与视觉测试

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

用户提出使用Blender生成素材。本机已验证Blender 5.2.2 LTS，程序路径为`G:/SteamLibrary/steamapps/common/Blender/blender.exe`。它承担场景与光学图像生成，既有C++/CUDA程序承担跟踪；真实CMOS及采集链仍需独立建模和实拍验收。

## 已实现的连接

`tools/blender_make_fixture.py`在Blender内运行，生成：

- 不透光槽底与两侧槽壁，默认12°俯仰；尺寸为占位参数。
- 40 mm球体，支持金属材质与漫反射对照。金属色、粗糙度及灯光功率未做实物标定。
- 固定相机与三盏同侧大面积灯光，包含反光、接触阴影与槽体遮挡。
- 沿固定倾角滑槽的解析运动，导出每帧相机坐标XYZ、速度、加速度、下一帧位置，以及合成帧时间戳。
- 可编辑`scene.blend`、PNG预览与32位场景线性OpenEXR。

相机按800×600、60°对角视场假设建立，目标fx=fy约866.025 px。4.6 mm焦距配合虚拟sensor_width只用于复现该像素内参，不能把虚拟尺寸当成OV2640实测有效成像区域。脚本从实际Blender投影矩阵导出K，求解主点shift，显式处理OpenCV整数像素中心与Blender图像边界坐标间的0.5 px差别。另以独立的world_to_camera_view检查不同视场点的投影。

OpenCV相机坐标为右、下、前；Blender相机局部坐标通过diag(1,-1,-1)转换。所有长度以米为单位。导出参考XY分别沿世界X与世界Z，属于配置参考系；相机本身相对其有斜视角。

首帧由真值给出目标位置与半径，仅用于排除自动初始化的不确定性；后续帧真值不输入跟踪器。运动为解析指定轨迹，非滑槽摩擦、转动惯量或控制动力学的仿真验收。默认未模拟球面划痕和各向异性材质。

## 运行

从仓库根目录使用PowerShell：

```powershell
& 'G:/SteamLibrary/steamapps/common/Blender/blender.exe' `
  --background --factory-startup --threads 2 --python-exit-code 1 `
  --python v2/tools/blender_make_fixture.py -- `
  --output v2/results/blender/steel --frames 48 --samples 32

python v2/tools/blender_replay.py --fixture v2/results/blender/steel --output v2/results/blender/replay
```

生成器默认用Cycles CPU和两个命令行渲染线程，不占用CUDA渲染设备。视频转码及C++跟踪回放仍会使用其正常运行环境，跟踪器继续使用CUDA。批量高质量渲染和跟踪性能验收应分开进行，避免GPU资源竞争混入计时。

可选参数：`--material diffuse`、`--pitch-deg`、`--wall-height`、`--light-scale`、`--exposure-ms`。第一轮采用静态瞬时曝光、不启用滚动快门与景深；正曝光参数换算为Blender帧单位的shutter，仍需单独验证时间积分收敛性及曝光亮度模型。

回放器将PNG经RGB565色阶量化后保存为无损FFV1视频，显式输入合成90 kHz时间戳，再调用现有球体跟踪器与分环节评估。`evaluation.json`中的pipeline PASS只表示渲染→导出→回放→评估连接成功，不表示金属球跟踪能力或精度达标。

首轮48帧默认auto极性下只有第一帧被接受，且该次球心误差约55 mm，无有效运动学状态。手动`blender_replay.py --edge-polarity dark`对照提取到更多边缘，但0帧通过更新；极性之外还存在内部反光、阴影/槽面边缘和低局部对比度的问题。首帧dark对照116个点中仅约8%靠近理论外轮廓，尚未做逐点语义归因。这个结果为未收敛占位场景的失败案例，不是对所有金属球/照明的泛化结论。

原生`ball_tracker_sphere --edge-polarity auto|bright|dark`仅为受控实验提供手动方向提示，默认仍为auto。新增选项前后，同一48帧auto回放的所有非计时输出完全一致，5项CTest通过。手动指定方向不是已经实现了稳健的自动极性估计。

2026-11-01增加了单帧128 samples材质/阴影控制与38组边缘候选审核。可选`--edge-mode local`允许两种亮暗方向并在预测半径附近选择梯度峰；它提高观测接受率，但未通过金属球精度、无球噪声负样本和初始化容差检查，**未替换默认legacy策略**。详见[LOCAL_EDGE_AUDIT.md](LOCAL_EDGE_AUDIT.md)。

`blender_render_control.py`从已有scene.blend生成首帧控制。分别创建steel128、diffuse128、steel128-no-shadow目录，设置`--samples 128`，后两者分别加`--material diffuse`和`--shadow off`。关闭球的shadow-ray可见性是非物理消融，不是照明建议。随后可用`benchmark_blender_controls.py --fixtures 控制目录 --output 审核目录`回放对照。

回放器还支持`--image-domain linear --linear-gain 4`，从EXR以固定尺度映射到RGB565，用于隔离预览响应曲线的影响。该链路没有真实CMOS噪声或实测ISP，固定尺度也不等于真实相机模拟增益。默认仍使用PNG预览链路。每次原生回放额外写入run_options.json，记录边缘模式、极性与实验状态。

## 必须保留的边界

1. **渲染采样噪声不是CMOS噪声。** 低samples时的Cycles噪声来自蒙特卡洛积分。需先做samples/seed收敛检查，再在独立传感器层加入经测量或明确标注的噪声；不能把提升samples当作OV2640降噪。
2. **预览颜色不是实测ISP。** 当前回放使用Standard/sRGB预览。保留线性EXR是为了后续实现光量、曝光、增益、噪声、响应曲线与RGB565的可控链路。Blender快门长度控制模糊区间，不应未经验证就把它当作实际曝光亮度控制。
3. **阴影和内部高光不是真实球轮廓。** 当前跟踪器可能把阴影边缘或反光结构作为观测，必须同时看接受率、球心误差和失锁，不能仅看模板分数。
4. **可见性标签是几何近似。** 通过128条略位于理论轮廓内侧的射线估计遮挡比例；不等于光度上存在足够对比度，也不是抗锯齿的精确分割真值。
5. **相机仍为无畸变针孔模型。** 真实K、畸变、镜头PSF、F/2.8景深、读出时间和曝光映射需在后续独立加入；60°方向及虚拟几何不能替代实拍标定。

## 后续素材矩阵

先固定解析轨迹与相机，分别改变球面粗糙度、灯面积/方位/强度、槽面材质/颜色与槽壁遮挡；加入漫反射球作为同场景对照。随后在渲染收敛的线性图像上增加传感器噪声与曝光/增益模型，再验证滚动快门、景深、镜头畸变和多个相似球。

若引入CAD，应记录模型尺寸、单位、球径和相机安装参考系，避免导入后随意缩放。若引入刚体物理，应先验证接触/摩擦与时间步长，再以求解器状态导出真值；首阶段解析轨迹更便于检查视觉误差。

参考：[Blender场景线性工作流](https://docs.blender.org/manual/en/dev/render/color_management/color_spaces.html)、[快门帧单位与运动模糊](https://docs.blender.org/manual/en/4.1/render/cycles/render_settings/motion_blur.html)。具体API已以本机5.2.2运行结果核验。
