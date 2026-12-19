# CAM2 Tailscale 兼容性检查（2026-11-18）

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

实机：Ubuntu 22.04 LTS / Linux 4.19.125 / AArch64。板上已有 Tailscale 1.92.3，tailscaled 服务 active、enabled；此次未安装、登录或改变路由。tailscale0 已存在，但状态是 NeedsLogin，没有 Tailscale IPv4 地址，不能当作远程链路已打通。

## 实机证据

- /dev/net/tun 存在；CONFIG_TUN=y、CONFIG_NETFILTER=y、CONFIG_IP_NF_IPTABLES=y、CONFIG_IPV6=y。
- systemd 可用；Linux 用户内存约 955 MiB，当时可用约 766 MiB，根分区可用约 47 GiB。额外硬件预留内存不计在 free 内。
- 未登录的 tailscaled RSS 约 45.2 MiB；进程长期平均 CPU 显示 0.3%，不代表视频传输或活跃隧道时的资源用量。
- wlan0 获得局域网地址并有默认路由；DNS 能解析控制端，curl 对 https://controlplane.tailscale.com 返回 HTTP/2 302。NTP 报告已同步。
- 服务启动历史有 policy routing 不支持告警；CONFIG_IPV6_MULTIPLE_TABLES 未启用，日志明确关闭隧道 IPv6。TUN 存在不等于完整的策略路由功能齐全。IPv4 普通节点路径须在登录后实测，不先启用子网路由或出口节点。
- 启动历史曾出现本地 DNS ::1:53 拒绝连接；本次控制端解析和 HTTPS 成功。

## 下一步

将 CAM2 登录到用户选定的 tailnet 后，用 IPv4 地址验证普通 SSH / 文件传输，检查直连或中继、延迟和断网恢复。初期保留现有 DNS 设置、不接收子网路由、不设置出口节点，USB 调试链保留。若标准 TUN 模式因裁剪内核失败，评估官方 userspace 模式，但其代理式用法与普通 Linux tailscale0 网络不等价。

Tailscale 适合远程调试、拉取录像和更新应用。若引入预览视频流，需在相机与推理同时运行时重测 CPU、带宽和 P99 帧间隔；控制闭环保持板端本地运行。

参考：[官方静态二进制安装](https://tailscale.com/docs/install/static)、[用户态网络](https://tailscale.com/docs/concepts/userspace-networking)、[Linux DNS](https://tailscale.com/docs/reference/linux-dns)。

## 登录后的局域网验证（2026-11-18）

用户通过触屏二维码完成授权。CAM2 已在线，Tailscale IPv4 为 198.51.100.10，tailscaled active。

工作站经 Tailscale 地址访问普通 SSH 成功，SSH 主机密钥与之前 USB 信任的 CAM2 密钥一致。1 MiB 随机文件上传再下载，SHA256 一致，临时文件已删除。选择 Wi-Fi 直连后复测：上传约 0.244 秒、下载约 0.181 秒，传输后 CurAddr 为 198.51.100.11:41641。五次 tailscale ping 明确经该局域网端点，延迟 1、2、3、2、2 ms。status 的 Relay 字段仍显示 tok，但本次有 CurAddr 且探测明确显示局域网直连，不能把 Relay 字段本身理解为正在经中继传输。

这证明本机至 CAM2 的 IPv4 SSH 和 SFTP 链路可用。USB 仍插着；没有验证跨公网、断开 USB 后的持续连接、Wi-Fi 漫游、重启自动恢复或并发传视频时的跟踪尾部延迟。
