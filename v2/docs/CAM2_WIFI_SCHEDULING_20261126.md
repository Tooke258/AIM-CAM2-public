# CAM2无线网卡与调度竞争：内核上下文切换取证

> 公开净化副本：个人路径与设备标识已替换，部分原始附件仅保留在私有归档；历史哈希不用于校验本副本。

2026年11月26日。用户提出无线网卡是否可能占用计算资源，本轮核对驱动、中断亲和性及实际任务切换，保留Wi-Fi、Tailscale、USB和网络服务原配置，未关闭网卡或改IRQ绑定。

## 本轮结论与范围

已取得双核内核上下文切换记录，并按同机CLOCK_MONOTONIC对齐采集帧：

- Wi-Fi是AIC8800，经MMC2/SDIO接入。IRQ48及其线程当前在CPU0，后处理主线程在CPU1。
- 原始记录中，CPU1确有无线收发线程活动；在本次约120秒帧窗口内，两条有活动的无线收发线程合计驻留约7.24ms。
- 本轮最慢帧附近，记录到闲置有线接口eth0的DHCP处理及systemd、日志任务与视觉链交错运行。
- 另一慢帧与本次SSH诊断登录重合，其systemd/dbus会话处理明确标为诊断引入的干扰。
- 本轮PC接收器未能连接结果服务：板端3601条观测均计入no_peer、0发送。本轮用于调度取证，原始日志完整保留。

## 设备状态与诊断方法

### 网络与中断现场

| 项目 | 本次读取 |
| --- | --- |
| 内核 | 4.19.125 |
| wlan0 | up、carrier1；aicwf_sdio驱动，aic8800模块 |
| eth0 | down、carrier0，仍存在ifup@eth0.service下的dhclient进程 |
| USB网络 | usb0/usb1均up；SSH通过10.6.100.1连接 |
| Wi-Fi中断 | IRQ48/mmc2，有效CPU0；irq/48-mmc2线程亲和性CPU0 |
| 摄像链中断 | IRQ42/43有效CPU1 |
| 本次帧窗口近似计数增量 | IRQ48：CPU0 500、CPU1 0；IRQ42：CPU1 7196；IRQ43：CPU1 17993；IRQ67/dwc3：CPU0 736 |

中断亲和性通过/proc/irq的effective_affinity_list及线程sched_getaffinity交叉检查，含义参考[内核IRQ亲和性说明](https://kernel.org/doc/html/v6.2/core-api/irq/irq-affinity.html)。中断计数来自100ms采样中最接近帧窗口的两个端点。

### 使用perf上下文切换事件

设备没有暴露tracefs，未安装perf或trace-cmd命令。进一步读取内核配置后，使用其已有PERF_EVENTS能力，通过perf_event_open的PERF_COUNT_SW_DUMMY及context_switch、sample_id_all记录上下文切换；该机制独立于常用调度tracepoint接口，见[Linux perf_event_open说明](https://man7.org/linux/man-pages/man2/perf_event_open.2.html)。

新增独立C记录器先经本机gcc编译、一秒能力检查，再随本轮采集运行。记录器绑定CPU0、nice19；每核32MiB RAM保存上限、2MiB内核环形缓冲区，另有16MiB中断计数保存上限。原始事件在RAM中暂存，停止后写出；没有修改采集App安装清单或引入逐帧SSH命令。

记录CLOCK_MONOTONIC、CPU、当前/下一任务PID/TID、COMM/FORK/EXIT及相关标记；每100ms另读取interrupts、softirqs和stat。后台看门进程在采集写出restore/summary后请求记录器停止，并设置独立最长时间上限。

### 完整性

| 项目 | 结果 |
| --- | --- |
| 内核记录窗口 | 约133.33秒，包含App启动及约120秒帧窗口 |
| CPU0原始事件 | 494775条，约19.80MB |
| CPU1原始事件 | 517809条，约20.72MB |
| 原始环形缓冲区/保存空间溢出 | 0 |
| PERF_RECORD_LOST计数 | 0 |
| SWITCH_OUT记录 | CPU0 247087、CPU1 258475 |
| 可比较的前后TID连续性不一致 | 0 |
| 前一TID为0xffffffff的记录 | CPU0 112、CPU1 142，单独保留，不冒充已识别任务 |
| 记录器/看门程序CPU0驻留 | 帧窗口约1225.3ms / 351.6ms |

调度时间线以SWITCH_OUT给出的下一TID构造驻留区间；COMM/FORK以及采集前后任务快照提供名称与归属。出现0xffffffff时保留未知前一身份；未把它当作普通有效TID。时间线及原始身份信息可复核。

## 采集与未连接事件

仍为已部署v0.5.1，37项文件校验通过。headless、120秒、无显示和诊断图、ROI310/410/1300/260、请求1080p30、8ms/gain1024、CPU0 nice=-10、CPU1后处理、轻量CPU/schedstat探针ON；B25机身灯读回1，Wi-Fi状态保持。沿用用户刚确认的静止10mm球/白槽场景。

会话`20261126T072334Z-4c965b87`生成3601帧，3601帧有原始亮斑，ACQUIRING 2、COARSE 3599。采集正常按时结束，AI ISP恢复1验证通过，退出时背光duty0，已保存GUI设置哈希前后相同。read→result全量平均18.535ms、P50 18.602ms、P95 21.612ms、最大32.814ms。

结果服务配置仍为10.6.100.1:18766、ON，但PC连接尝试未建立会话。板端最终offered3601、no_peer3601、sent/acked/connections均0；PC接收器最后超时。早期将“没有接收输出”误判为“相机启动延迟”，随后读取板端完整采集文件纠正了判断。此状态与内核记录一起归档。

## 抓到的任务竞争

### F2457：闲置eth0 DHCP与系统任务

测量窗口约81.888秒，read→result为32.814ms。该帧生产端A段约19.469ms，consumer开始前约1.599ms，consumer处理墙钟约11.746ms；consumer线程CPU约7.922ms、可运行等待约3.592ms。

| 所在窗口 | 记录到的任务驻留 |
| --- | --- |
| CPU0、生产端A段 | systemd约6.208ms、ISP_RUN_0约4.762ms；producer主线程约7.349ms |
| CPU1、consumer开始前 | systemd-journal约1.247ms |
| CPU1、consumer处理窗口 | dhclient-script约1.794ms、systemctl约1.307ms，另有日志与少量其他任务；consumer主线程驻留约8.205ms |

对应日志中，PID1936的dhclient属于ifup@eth0.service，参数明确包含eth0及dhclient.eth0的PID/lease路径；该时段报告“No DHCPOFFERS received”和“No working leases ... sleeping”。Wi-Fi使用另一udhcpc进程、参数为wlan0。附近还记录到avahi-monitor的周期IP列表检查。

因此，这一事件里已观察到**有线eth0的DHCP后台路径和系统任务参与跨核竞争**，并有consumer可运行等待计数交叉支持。

**图像留存于私有归档：最慢帧的双核任务驻留时间线**

### F3007：本次SSH登录造成的诊断干扰

约100.220秒，read→result为27.417ms。consumer处理窗口中，dbus-daemon驻留约3.660ms、systemd约2.776ms，consumer可运行等待约7.064ms。

同一时段journal明确记录本次SSH连接、systemd-logind创建root会话c31，以及systemd启动该会话。该窗口与检查采集状态的SSH核对重合，作为**诊断引入事件**标注；原始帧保留。

### 其他类型

F1101的consumer处理窗口中，kworker/1:2H-kblockd驻留约1.561ms；其开始前窗口还有相机/ISP、unbound worker和kblockd交错。不同慢帧的竞争者及等待分布分别保留。

## Wi-Fi在本次窗口内的活动

| CPU | 任务 | 帧窗口内累计驻留 |
| --- | --- | ---: |
| CPU0 | irq/48-mmc2 | 9.436ms |
| CPU0 | 有活动的aicwf_bustx_thr | 1.258ms |
| CPU1 | 有活动的aicwf_busrx_thr | 6.790ms |
| CPU1 | 有活动的aicwf_bustx_thr | 0.449ms |
| CPU1 | wpa_supplicant | 1.391ms |
| CPU1 | 四条有活动的tailscaled线程合计 | 约91.167ms |

这些任务并非完全没有运行；本轮最明确的长帧竞争证据落在eth0 DHCP、系统/日志任务与本次SSH会话路径。

**图像留存于私有归档：全量帧状态与诊断计时**

## 不能确定、不能肯定、不能推断的事项

- 本轮没有Wi-Fi开/关或无线驱动停用对照，不能排除其他无线流量、扫描、漫游或共享资源条件下的影响，也不能把本轮累计占用低推成任意条件下都低。
- 调度驻留区间包括任务上下文里的硬/软中断及其他不可区分工作，不等于该任务精确CPU执行时间。中断次数不等于中断耗时；100ms计数也不能复原每次IRQ持续时间。普通kworker可能执行网络工作，不能仅凭名字全部归类为非网络。
- perf记录无LOST及环形溢出，支持本记录的连续性检查，但不能填补0xffffffff身份，也不能指定每个内核调用栈。COMM为内核任务名，不能将继承名称自动当作Python线程角色。
- F2457直接记录了任务交错及runqueue增长，但未做暂停eth0 DHCP对照，不能把它的全部额外延迟归给DHCP，或保证停用后所有长尾消失。日志中未获租约与脚本发生相邻，不替代完整父子调用栈。
- F3007含本次SSH诊断干扰，不能当作完全静默部署的自然基准；本轮记录器、看门进程及内核事件生成也增加开销，不能与无探针USB基准直接做性能提升比较。
- PC未建立结果连接的具体原因尚未隔离；不能声称本轮验证了TCP传输，也不能将它与带接收器的前轮做传输延迟对照。本轮状态与“采集启动缓慢”不同。
- 原始亮斑覆盖不等于物理球心精度；帧时间戳仍为SDK read返回，资格位未升级。此前F338及另一诊断轮F3不自动与本轮最慢事件共因。

## 下一步对照

1. 正式记录窗口内不做SSH轮询；启动前部署好本机记录和看门，结束后再取数。
2. 单独对闲置eth0 DHCP路径做可恢复暂停/恢复对照，Wi-Fi、USB及其他服务保留；记录接口状态和干预时间，避免一次暂停多项任务。
3. 周期IP检查已有历史对照材料，按当前新事件另行评估；不把旧“暂停后仍有尖峰”的结果遗忘，也不永久停用后台服务。
4. 如果eth0对照后仍有长尾，再对Wi-Fi后台活动/亲和性做独立对照；先保证USB管理和结果连接，并准备本机自动恢复。
5. 若需带传输基准，先在测量前确认接收握手成功并全程保留连接，再开始计时；单独排查本轮结果端未连接事件。

## 归档

完整工作区：outputs/cam2-sched-trace-20261126，含原始双核perf记录、100ms中断计数、采集日志、任务快照、控制和看门脚本、诊断SSH日志、编译源码及全部慢帧上下文。

仓库保留任务切换分析（原始附件未公开）、采集与原始文件哈希（原始附件未公开）、网络/内核前置核对（原始附件未公开）、接口与journal核对（原始附件未公开）、[C记录器源码](../tools/perf_switch_recorder.c)。本轮未修改网络服务状态、IRQ亲和性、App安装包、模型或算法门限，未Git提交；所有诊断进程已完成或超时退出。
