# Jetson 环境记录

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

记录日期：2026-10-31。以下版本由用户提供，尚未通过板端命令或构建核验。

| 项目 | 用户提供的值 |
|---|---|
| 设备 | NVIDIA Jetson Orin Nano Super |
| JetPack | 7.2.1 |
| Jetson Linux | 39.2.1 |
| 操作系统 | Ubuntu 24.04.4 LTS |

结构化记录见 `../configs/jetson-environment.json`。该文件只用于环境清单，不改变PC运行参数、CUDA编译选项或已发布的基础标签。

CUDA、cuDNN、TensorRT、OpenCV及其CUDA模块的实际版本/可用性，以及设备识别、功耗模式、采集接口和运行性能，均待板端检查。不得仅根据本记录推断软件组合已兼容或代码已在Jetson运行通过。
