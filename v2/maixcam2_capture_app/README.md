# AIM 素材采集 v0.2.0

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

独立 CAM2 触屏 App，ID `aim_material_capture`。采集未有损压缩的相机 NV21 ROI，回到 PC 比较算法。v0.2.0已安装，支持相机60FPS连续读入、选帧保存30FPS，沿用高帧取景表现较好的成像模式；仍保留30/30及60/60。三种模式的共用核心短时板端验收通过，本轮未实测触屏启动/停止全流程。详见[选帧版本与验收](../docs/CAM2_MATERIAL_DECIMATION_20261202.md)。

v0.1.1修复30FPS预览误用1920×1080窗口、造成视场比高帧取景窄的问题：统一以源图坐标编辑ROI，再按本机模式换算附加预览通道窗口；源图和保存ROI坐标不变。已检查30/60FPS全景、中心2倍和偏心4倍。**旧版预览框选过的ROI需按修复后的全景重新确认。**详见[视场修复报告](../docs/CAM2_MATERIAL_FOV_FIX_20261202.md)。

v0.1.2增加3000µs，v0.1.3增加2500µs；当前曝光挡位为1000/2000/2500/3000/4000/8000/12000µs，升级不自动修改保存的曝光或ROI。固定姿态对照结果见[曝光、遮屏与机身灯对照](../docs/CAM2_EXPOSURE_SCREEN_PROBE_20261202.md)。

v0.2.0新增`source_fps`：0表示跟随保存FPS，兼容旧设置。升级不自动改变原30FPS成像配置；**请在SET点左上CAM/SAVE，切到`CAM 60 / SAVE 30 FPS`并SAVE SETTINGS**。三档循环为60/30、60/60、30/30。预览按CAM选择成像模式，RAM预算和保存数量按SAVE计算。曝光必须小于CAM帧周期；60FPS下不能使用≥16.67ms曝光。

## 触屏操作

1. 退出其他相机/跟踪 App，打开「AIM 素材采集」。初始保留当前补光状态，不自动点亮；`LAMP ON/OFF` 立即手动控制。
2. `+/-` 放大缩小，拖动平移；`FIT` 在全景和容纳 ROI 间切换。`BOX` 拖框选区；`ROI` 数值编辑 X/Y/W/H，支持宽度 1920、任意合法长宽比、偶数对齐和最小 64×64。
3. `SET` 设置CAM/SAVE帧率组合、5/10/15/30/60/120秒、RAM上限、曝光、模拟增益和场景标签。点击字段循环切换。标签有静止、慢速、快速、空槽、杂光、距离变化和标定。
4. `IMPORT TRACKING ROI` 只读取原跟踪 App 的 ROI；`SAVE SETTINGS` 只保存本采集 App 的配置。首次打开且没有本地配置时会尝试导入原跟踪 ROI。
5. `RECORD >` 显示确认页和按当前可用 RAM 计算的容量。`START CAPTURE` 保存本地设置，关闭预览相机，预分配并触碰 RAM，然后由独立采集线程打开相机、稳定曝光，倒数 3 秒开始。
6. 采集中只有低频数字状态，不显示图像；可以点 `STOP AND SAVE` 提前结束。到时长或 RAM 容量也会停止，不循环覆盖旧帧。
7. 采集结束后关闭相机、写原始帧和索引，显示 `SAVING`；出现 `DONE / SAVED` 才表示保存完成。相机异常时保留已成功复制的帧，结果注明 `capture_error`，不能当作完整时长。
8. 写盘失败显示 `SAVE_FAILED`，RAM 数据保留。释放存储空间后点 `RETRY SAVE`；不重新开相机、不重新采集。未保存前退出请求会留在重试页，断电/强杀仍会丢失尚在 RAM 的内容。
9. `BACK TO PREVIEW` 可采下一段，`EXIT` 返回桌面。退出恢复进入时读回的机身灯和 AI ISP 状态。相机锁与既有跟踪/取景 App 共用。

## 数据与容量

配置：`/maixapp/share/aim_material_capture/settings.json`。

每段：`/maixapp/share/aim_material_capture/captures/<UTC标签-随机ID>/`：

| 文件 | 内容 |
| --- | --- |
| `session.json` | 实际 ROI、请求 FPS、曝光/增益请求和读回、补光、RAM 计划、停止原因、文件 SHA256、时间资格 |
| `frames.nv21` | 每帧连续 Y 平面、交错 VU 平面，帧间无头，未缩放、未叠加、未有损编码 |
| `frames.jsonl` | 每帧字节偏移、长度、软件帧序号、read 开始/返回、复制完成时间 |
| `sdk_reads.jsonl` | v0.2.0每次成功SDK读帧的原时间及保存/主动跳过/复制失败决定，文件SHA256保存在session |

这里的「原始」指相机 SDK 输出的 **ISP 后 NV21 像素**，不是传感器 Bayer RAW。使用 1920×1080 源通道，软件复制 ROI；不是硬件前级裁切。缩放只作用于独立预览通道。

按 `宽×高×1.5` 字节/帧计算，1920×260 在 30FPS 约 22.46MB/s、60FPS 约 44.93MB/s。15 秒/30FPS 约 337MB（十进制）；全幅 1080p/30FPS 则约 93.31MB/s。RAM 上限默认 512MiB，实际还限制为 `min(配置上限, MemAvailable/2, MemAvailable−256MiB)`。容量不足时提前停止并标为 `ram_capacity`，确认页提前显示估计秒数，不承诺一定录够请求时长。

采集期不运行 YOLO、亮斑/轮廓算法、图像编码、原图写盘或网络传图；GUI 约 2Hz 更新数字，仍有线程和显示开销。帧数据在独立预分配存储中持有，不把 SDK 借用地址留到下一帧。

60/30模式持续读取相机，按成功读序号保留0、2、4……帧，跳过1、3、5……帧；不通过暂停读帧降速。每张保存图保留对应真实read时间，并在frames.jsonl记录`sdk_read_index`。完整读日志在RAM中有界预分配、采后写盘；主动跳帧不叫传感器丢帧，未保存的图像不会混入数据。计划同时计入帧索引与全部读日志的内存。

## PC 校验与导出

将整个会话目录通过USB网络取回PC，保留全部文件及目录关系，新版包含四个文件。PC使用项目已有NumPy/OpenCV；MP4另用已有PyAV。MaterialDataset兼容旧三文件格式，新版会校验选帧索引、全部读日志及其SHA256。

```powershell
# 在 AIM-CAM2 仓库根目录；替换 SESSION 为实际本地会话路径。
python v2/tools/review_material_capture.py SESSION --verify
python v2/tools/review_material_capture.py SESSION --verify --png-dir NEW_PNG_DIRECTORY
python v2/tools/review_material_capture.py SESSION --verify --video NEW_REVIEW.mp4
```

PNG 是原分辨率 ROI、无叠加、无损。MP4 是查看用的有损副本，包含帧号、读帧时间、ROI、整段时间线和长间隔标记；使用原 read-return 时间设置 PTS。**算法回归读取 NV21 或 PNG，不用查看用 MP4 代替原图。** `--stride N` 仅影响导出，默认 1；原始目录不修改。

程序接口：`material_dataset.MaterialDataset(path, verify_hashes=True)`，通过 `.frames()` 得到 `(同帧元数据, packed_nv21)`。ROI 内坐标还原为全图时加 `session.settings.roi` 的 X/Y；是否还要恢复模型 letterbox 由具体检测器处理。

## 不能确定、不能肯定、不能推断

- CAM/SAVE是请求值；v0.2.0本轮60/30约5秒内读300帧、保存150帧，另有30/30及60/60短时记录。不代表长期、含触屏渲染或算法整链性能验收。
- `frame_id`是保存帧序号，`sdk_read_index`是成功SDK读序号，都不是传感器曝光ID。连续序号不证明传感器无掉帧/重复帧，静止画面相同也不能判断重复曝光。
- 时间戳来自板端 `CLOCK_MONOTONIC`，记录 read 开始/返回和复制完成；没有曝光时间戳、没有 USB 跨机时钟对标。UTC 目录名只是标签，未声明系统 UTC 已校准。
- 超过 1.5 个请求帧周期的 read-return 间隔只作为诊断标记，不是传感器掉帧计数。
- 曝光固定并读回；增益 setter 的模拟增益与 getter 的系统总增益分别记录，不要求数值相等。白平衡使用 SDK 默认，未锁定/未验证，颜色和亮度仍可能受其影响。
- 对焦环、距离、灯与光轴位置不会由 App 自动测量；变更这些条件应新开会话并记录安装备注。旧内参不自动认定仍有效。
- 连续原始采样也有内存复制、SDK 释放和系统调度成本；不承诺零扰动。后续以独立采集测试检查间隔，再把 PC 算法候选送板端做性能验收。

## 构建

```powershell
python v2/tools/prepare_capture_app.py --output NEW_STAGING_DIRECTORY
# 在 staging 内，使用项目已有的官方 maixtool 环境：
python -m maixtool release
```

相机接口核对依据：[官方Camera API](https://wiki.sipeed.com/maixpy/api/maix/camera.html)的`read`、`skip_frames`、`add_channel`，以及[官方Image API](https://wiki.sipeed.com/maixpy/api/maix/image.html)。NV21借用视图沿用项目已有BorrowedNv21布局校验；v0.2.0安装后15项manifest及原设置/素材/其他App保护检查通过。
