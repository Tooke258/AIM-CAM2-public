# CAM2 Tailscale 触屏前端

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

Launcher 中打开「Tailscale 连接」。只查看状态，不占相机或 NPU。

- CONNECT：启动已安装的 tailscaled，保留当前账号和其他设置，仅设置不接管 DNS、不接受子网路由，然后连接。首次登录后屏幕显示二维码，使用手机完成账号授权；二维码不保存到文件或日志。
- DISCONNECT：断开 Tailscale，保留账号。不会关闭 Wi-Fi 或 USB 网络。
- REFRESH：重新查询状态；正常情况下每两秒自动更新。
- EXIT：返回桌面，已建立的 Tailscale 连接继续由后台服务维持。

CONNECTED 表示本机服务报告 Running 且 Self.Online 为真，显示的 IPv4 可用于下一步 SSH 验证；它不代表已经测过远程直连、文件传输或穿透延迟。ADMIN APPROVAL 表示需在 Tailscale 管理端批准设备。首次连接的请求最多等待约 12 秒，屏幕工作线程不阻塞触屏。

环境：CAM2 上已有 Tailscale 1.92.3、systemd、OpenCV 4.12（需 QRCodeEncoder）和 MaixPy。应用不安装或升级 Tailscale，不改内核、不启用出口节点或转发。设备内核的 IPv6 策略路由有限，首轮用 IPv4 验证。

打包：在本目录执行官方 maixtool release。安装包用 MaixVision 或板端 app_store install 安装；不需要发布到 MaixHub。只读自检：python3 main.py --probe。兼容 Launcher 传入的空启动参数。

2026-11-18：已完成板端状态与二维码生成自检；触屏登录和退出由 Launcher 操作验证。没有代用户登录 tailnet，也没有为测试执行连接或断开操作。

登录后验证：用户已完成二维码授权，工作站通过 Tailscale IPv4 成功连接普通 SSH，1 MiB 文件往返校验通过，局域网 Wi-Fi 直连延迟为 1–3 ms。公网和重启恢复另测。
