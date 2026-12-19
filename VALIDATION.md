# 公开快照的离线验证

日期：2026-12-19。验证对象为本公开净化副本；未连接CAM2、Jetson或电机。

| 检查 | 结果 |
| --- | --- |
| Python源码语法解析 | 521份通过 |
| 视觉算法单元测试 | 726项，0失败/错误，跳过46项 |
| 接收解算App单元测试 | 33项，0失败/错误，跳过1项 |
| 接收App `app.py --verify` | 冻结数值回放通过；报文会话ID与CRC已随匿名化同步重编码 |
| 隐私规则复扫 | 未发现已知原个人标识、设备UUID或非通用设备地址残留 |
| 公开图片检查 | 13幅球槽裁切/统计图/图标，无EXIF；含现场画面的原图和内嵌图片HTML未公开 |
| Git历史 | 独立初始化，仅包含净化后的公开快照 |

视觉测试在具备NumPy、OpenCV、PyAV、SciPy、Pillow及imageio-ffmpeg的既有PC环境运行；其缺少的纯Python辅助包通过临时测试目录提供，未更改研究仓库或全局环境。接收App用标准库单独验证。

跳过项包含需要原生编译后端、外部模型/场景等条件的检查；不是新的板端、CUDA/NPU、时序或物理精度验收。原报告中的历史实测结果与本次离线功能验证分开保留。

测试入口：

```sh
python -m unittest discover -s v2/tests -p 'test_*.py'
cd jetson_app
python app.py --verify
python -m unittest discover -s tests -v
```

完整视觉测试需自行配置`requirements-dev.txt`所列依赖及所需外部工具；缺失可选环境时应保留明确的跳过/错误记录。
