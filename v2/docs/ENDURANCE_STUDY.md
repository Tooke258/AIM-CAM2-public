# 对角视场假设与离线长跑

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

用户补充：60°通常按对角FOV理解。此处记录为用户假设，尚未从原规格图或实拍标定核实。800×600横向使用时宽高比4:3，竖向可描述为3:4；在方形像素、居中主点的针孔模型中：

```
f = sqrt(800²+600²) / (2*tan(60°/2)) ≈ 866.025 px
水平视场 ≈ 49.583°
垂直视场 ≈ 38.213°
```

新的参考配置为configs/sphere-synthetic-dfov60.json。此前60°水平视场的合成测试保留为历史对照，不改写其验证结果。真实内参仍需结合实际有效成像窗口和标定确认；不能把FOV方向假设变成已验证的硬件参数。

## 新对角视场示例

```powershell
python v2/tools/make_sphere_fixtures.py --fov-axis diagonal --output v2/assets/sphere-diagonal
.\v2\run-sphere.ps1
```

生成器默认仍保留horizontal以兼容旧实验；新数据须显式传diagonal。长跑脚本会自行显式指定diagonal并检查元数据。

## 不依赖LLM的任务

run_endurance_study.py只调用本地Python、FFmpeg、C++/CUDA程序和设备查询，不调用LLM、网络或云端服务。每项结果记录参数、原始CSV、原生程序日志与统计，结束后保留报告，不自动覆盖模型参数或推送Git。

- 基础锚点：完整/畸变/倾斜平面/遮挡、突然反向、周期运动。
- FOV轴类型误用对照：真值为对角60°，故意用水平/垂直60°内参处理。
- 焦距与球径误差：各21档±4%，共441项组合。
- 外参误差：7档参考高度偏移与7档平面倾角误差，共49项。
- 主点误差：5×5像素偏移组合。
- 滤波与成像压力：6档jerk PSD、4档边缘噪声权重，配合噪声、模糊、渐晕及变向/遮挡场景。完整计划最多2252项，时间预算不足时保留已完成部分。
- 单进程长跑：2秒周期图像反复回放，跨循环位置与导数连续，检查跟踪、耗时、进程工作集、整卡显存/利用率/温度。

FFmpeg噪声strength不是实测传感器高斯sigma；渐晕不是对镜头Relative illumination 54.34%的精确标定，模糊也是压力模型。参数扫描只是量化条件敏感度，不能替代真实标定或真实视频验收。

比较滤波配置时只使用所有24组参数都已完成的共同场景，保留位置/速度/加速度和预测误差、准确观测率及变向恢复结果，不按单一误差自动选择“最优”。条件误差只在有输出的帧统计，必须同时查看覆盖率和运行失败数。

## 启动、状态、停止、续跑

从仓库根目录执行，替换输出目录：

```powershell
python v2/tools/run_endurance_study.py run --output v2/results/long-study --minutes 25 --soak-seconds 300
python v2/tools/run_endurance_study.py status --output v2/results/long-study
python v2/tools/run_endurance_study.py stop --output v2/results/long-study
python v2/tools/run_endurance_study.py run --output v2/results/long-study --minutes 25 --soak-seconds 300 --resume
```

不建议直接强杀。停止请求会保留已完成试验；未完成的单项不计入成功，续跑会重做它。程序检查可执行文件、脚本和输入素材指纹，避免将改版后的数据悄悄混入同一轮结果。每轮预算上限240分钟，磁盘不足时停止新试验。

Windows后台启动必须隐藏窗口并将stdout/stderr写入日志。任务本身不会弹出窗口或自动发消息，报告在各试验完成时更新。单进程长跑阶段可另外看telemetry.jsonl。

## 输出与解释

- progress.json：当前阶段、已完成/失败数量、最近更新时间、预算。
- REPORT.md：阶段性分组结果及共同场景下的滤波比较。
- results.jsonl：完整逐项汇总；trials/保存细节。
- filter-comparison.json：候选配置的公平场景对照，不自动应用。
- soak/summary.json、soak/analysis.json：连续回放的原生统计与条件误差。
- telemetry.jsonl：原生进程工作集、整卡GPU数据。

GPU数据是整卡查询，不是该进程独占显存；工作集包含分配器缓存和随帧数增长的计时样本，不能仅凭上涨判定泄漏。连续回放以离线速度运行，不代表相机实际帧率或Jetson性能。所有物理量仍依赖合成球径、内参、外参和时间假设。
