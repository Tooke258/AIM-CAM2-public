# 主动高光基线 v0.5.2

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

2026-11-29，按用户要求保留当前主动高光路线。冻结的是已经安装过的 v0.5.2 安装包及其逐文件清单；没有将旧 Git HEAD 标记成新版本，没有提交或推送当前大量未提交的研究工作。

## 归档与恢复

独立归档位于 `/workspace/project/outputs/cam2-active-glint-baseline-20261129/`：

- `aim_glint_30_v0.5.2.zip`：完整安装包，包含运行时 Python、模型和原生库；恢复时优先使用这个原包。
- `manifest.json`：37 项安装载荷的 SHA256，已从 ZIP 内重新校验全部通过。
- `baseline.json`：安装包、补充源码包、既有部署证据的哈希及资格状态。
- `supplemental-source.zip`：15 个关联源码/测试/说明文件快照；不代表已经验证原生库可逐字节重编译。
- `evidence/`：之前的安装核对、12 项 App/ROI 测试和 UI 启动记录。归档阶段没有重新操作设备或启动相机。

仓库内同一份索引为 provenance JSON（原始附件未公开）。归档脚本位于 outputs 下的 `freeze_active_glint_20261129.py`，拒绝覆盖已有归档。

安装包 SHA256：`452e7a107619982b621abc376552b9caed402f0ca3c85e6158df8f9a4dbf196c`。

## 保存的功能范围

CAM2 机身补光白斑检测，YOLO 粗定位、局部高光跟踪，C++ 原生处理与流水线；触屏配置、手动补光开关、可配置软件 ROI、低频预览、USB 网络 TCP 结果输出及状态/时间字段。v0.5.2 修复 ROI 宽度编辑受旧 X 限制的问题，算法、模型和原生库未因本次编辑修复改变。

输出像素坐标是全图坐标，不能直接称为经过几何补偿的球心。当前输出协议及资格位保持原样。已有性能结论和限界见 [USB 输出测试](CAM2_USB_OUTPUT_20261126.md) 与 [ROI 修复](CAM2_ROI_EDITOR_FIX_20261129.md)；没有重新验证任意 ROI、60 FPS 或硬实时上界。

## 与内参标定的界面

用户确认 11 月 19 日后调整过对焦。旧内参只保留为历史候选，不作为当前焦点的有效标定。`intrinsics_qualified`、`ball_center_valid`、`metric_valid`、`exposure_timestamp_valid` 继续为 false。新标定不覆盖本归档安装包。

下一轮见 [当前焦点重新标定](CAM2_INTRINSICS_RESTART_20261129.md)。
