"""Write the error attribution and prerequisite report from completed, retained trial results."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);args=p.parse_args();out=args.study.resolve()
    data=json.loads((out/'results.json').read_text());cases=data['cases']
    assert json.loads((out/'checks.json').read_text())['checks']=='PASS'
    def value(case,key,stat='p95',scale=1):
        v=cases[case][key][stat];return '无有效样本' if v is None else f'{v*scale:.3f}'
    lines=['# 匹配、轮廓、滤波与预测：分环节误差测试及改进基础','',
        f'完成{len(cases)}组回放，每组120帧；全部为本地合成数据。诊断开关对照额外回放一次，不计入场景数。参数为800×600、30 FPS、对角60°、40 mm球径、约0.3 m光轴深度，物理参数完全已知。结果用于软件归因，不是OV2640实测误差预算。','',
        '本轮完成：生产程序可选诊断输出、事后无时间先验的逐帧球体拟合、独立图像形成压力视频、时间戳对照、误跟踪与协方差覆盖率统计。没有把逐帧真值喂给跟踪器；每次只给首帧目标位置和尺寸，用于排除自动初始化选择目标的影响。自动初始化能力不在本轮验收内。','',
        '## 测试如何拆分','',
        '| 环节 | 记录与比较对象 | 解释边界 |','|---|---|---|',
        '| 模板定位 | NCC峰与真实轮廓椭圆中心比较，记录峰值是否用于搜索 | 模板只定位搜索区域，不直接作为最终球心；椭圆中心和球心投影分开 |',
        '| 边缘提取 | 所有输出边缘点到真实球体轮廓的有符号Sampson距离 | 保留背景污染和系统偏差；不只看拟合后被留下的内点 |',
        '| 逐帧几何 | 对同一批边缘做无时间先验的鲁棒XYZ拟合 | 搜索区域与初始化仍受生产跟踪器影响，不是完全独立的检测器 |',
        '| 状态滤波 | 生产后验XYZ及速度、加速度与真值比较 | 与逐帧拟合的差异包含先验和优化差异，不能把方差简单相减当成独立误差 |',
        '| 导数对照 | 同帧的逐帧位置作3点速度/4点加速度后向差分，与滤波导数比较 | 都对应当前时刻；只比较连续4帧拟合成功、完整可见且无导数突变的共同样本 |',
        '| 预测 | 当前后验直接保持不动，与匀加速外推下一帧分别比较 | 时间跨度固定为1/30 s；不是发布时刻补偿 |',
        '| 可靠性 | 完整观测率、≤2mm准确观测率、遮挡误接受、所有有效状态误差、恢复时间 | 避免只用成功观测的条件误差隐藏失锁和跟错目标 |','',
        '## 清晰条件下的误差来源','',
        '| 输入 | 模板峰误差P95 (px) | 边缘有符号均值 (px) | 逐帧XYZ误差P95 (mm) | 后验XYZ误差P95 (mm) | 后验球心投影误差P95 (px) |',
        '|---|---:|---:|---:|---:|---:|']
    for name in ['clean_rgb888_ffv1','clean_rgb565_ffv1','clean_rgb565_h264']:
        r=cases[name];lines.append(f'| {name} | {value(name,"template_peak_px")} | {r["edge_signed_mean_px"]:.4f} | {value(name,"frame_only_position_m",scale=1000)} | {value(name,"posterior_position_m",scale=1000)} | {value(name,"posterior_center_px")} |')
    lines+=['','FFV1保存RGB色阶结果，避免有损编码干扰；RGB565在生成端量化，H.264为同一图像形成条件下的额外有损编码对照。此处只代表当前编码参数。','',
        '模板峰通常有整数像素定位误差，但最终球心会由亚像素轮廓几何进一步确定。因此不能把模板峰误差直接换算为最终米制误差，也不能把模板精细化当成已经找到的首要精度瓶颈。RGB565与编码对轮廓半径的细小偏移，会在距离反演中被放大。','',
        '近轴一阶估计可用 z≈fR/r：δz/z≈δf/f+δR/R−δr/r。在z≈0.3 m、f≈866 px、R=20 mm时，r约58 px；半径偏0.1 px约对应0.52 mm深度偏差，同样0.1 px的横向中心偏差只约0.035 mm。这是量级说明，实际程序使用精确球体离轴模型。','',
        '## 运动学滤波是否改善结果','',
        '| 场景 | 逐帧差分速度RMSE (mm/s) | 滤波速度RMSE，共同样本 (mm/s) | 逐帧差分加速度RMSE (m/s²) | 滤波加速度RMSE，共同样本 (m/s²) | 保持当前点的下一帧误差RMSE (mm) | 外推下一帧误差RMSE (mm) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name in ['clean_rgb565_ffv1','noise8','stationary_noise8','rails','fast_sharp','abrupt_reversal']:
        lines.append(f'| {name} | {value(name,"frame_only_velocity_m_s","rmse",1000)} | {value(name,"posterior_velocity_matched_m_s","rmse",1000)} | {value(name,"frame_only_acceleration_m_s2","rmse")} | {value(name,"posterior_acceleration_matched_m_s2","rmse")} | {value(name,"next_position_without_extrapolation_m","rmse",1000)} | {value(name,"next_position_m","rmse",1000)} |')
    lines+=['','原始位置差分会放大帧间噪声，滤波用于降低这部分导数误差；它不能消除轮廓半径、标定或时刻定义的系统偏差。突然反向附近不把理论导数不连续点当成有限加速度，差分对照还排除了跨越该点的窗口；预测误差仍保留这一事件，不能从导数对照表推断无响应滞后。静止加噪场景中，外推预测误差反而大于保持当前点，说明还需要验证静止/运动模式切换及近零速度约束。','',
        '## 压力测试：误差与覆盖率一起看','',
        '| 场景 | 完整轮廓观测率 | 完整轮廓准确率≤2mm | 接受观测XYZ误差P95 (mm) | 所有有效状态XYZ误差最大值 (mm) | 95%条件椭球经验覆盖率 |',
        '|---|---:|---:|---:|---:|---:|']
    for name,r in cases.items():
        coverage=r['empirical_position_ellipsoid_95_coverage'];coverage='无样本' if coverage is None else f'{coverage:.1%}'
        lines.append(f'| {name} | {r["full_observation_rate"]:.1%} | {r["full_accurate_rate_2mm"]:.1%} | {value(name,"posterior_position_m",scale=1000)} | {value(name,"valid_all_visibility_position_m","max",1000)} | {coverage} |')
    lines+=['','完整轮廓误差只对接受的完整可见观测统计。导数、预测、所有有效状态误差和协方差统计排除前30帧，后者还包括遮挡期间，以便暴露跟错干扰球。95%椭球按相机三维位置协方差与χ²(3)=7.815门槛统计，仅为本轨迹的条件一致性诊断，样本相关、随机种子有限，不能视为已完成概率校准，也不包含内参、球径、外参和硬件时序误差。','',
        '旋转纹理、球面亮斑和双条轨道背景均为有限强度的说明性压力，不代表真实镜面反光、任意遮挡物、复杂背景或真实传感器特性。暗球/亮背景、低对比度叠加强噪声等组合、初始短弧和真实ISP处理尚未覆盖。噪声为量化前的像素高斯噪声（sigma=3或8灰阶），不是OV2640实测模型。少量噪声可能改变量化偏差、使某些统计略好，不应据此推断真实噪声有益。','',
        '### 曝光与滚动读出','',
        'fast_sharp与5/15/30 ms曝光使用相同快速轨迹；最长速度约0.22 m/s。曝光图像对称于参考时刻，用5个时间样本积分；rolling20ms在此基础上让每个原始行的曝光中心随行号变化，整帧假设20 ms读出、5 ms曝光。它们是测试假设，不是OV2640已测参数。球心真值取参考行300的曝光中心。当前球体模型仍按单个时刻拟合，所以形变残差、拒绝率和位置偏差都应计入结果。','',
        f'5 ms曝光在此轨迹上完整准确观测率为{cases["fast_exposure5ms"]["full_accurate_rate_2mm"]:.1%}；15 ms与30 ms分别为{cases["fast_exposure15ms"]["full_accurate_rate_2mm"]:.1%}与{cases["fast_exposure30ms"]["full_accurate_rate_2mm"]:.1%}。较长曝光已让单时刻球体模型不够可靠；比较接受观测误差时必须同时看拒绝率，避免只留下容易帧而误判。安装时应优先通过曝光控制和照明避免过长拖影，再评估运动成像补偿。','',
        '本测试滚动场景的球位于图像中部，不能把其误差当成画面所有行、所有速度方向的上限；还需覆盖上下边缘与不同运动方向。','',
        '### CMOS曝光与环境照明','',
        '此处曝光时间指CMOS像素的感光积分时间；滚动快门下各行有各自的积分起止时刻。30 FPS的33.3 ms是帧周期，不能直接当作曝光时间。实际系统应记录或锁定曝光与增益，核验自动曝光是否改变了积分时间。',
        '控制照明可支持更短曝光：提高且稳定照度，让短积分仍有足够信号，并尽量控制增益和噪声。保持原长曝光而仅提亮画面，不会消除运动拖影。光圈、增益、反射率和近似线性响应不变时，把5 ms降到1 ms，维持同等收光量约需5倍照度；具体照度与可接受增益必须实测，并避免高光饱和和照明频闪。',
        '拖影量级可用B≈图像轮廓运动速度×曝光时间估计。近轴横向运动示例：f≈866 px、Z≈0.3 m、v≈0.22 m/s，对应约635 px/s，1 ms约0.64 px拖影，5 ms约3.2 px；控制在约1 px对应约1.6 ms。它是几何量级估计，不是OV2640已验证的曝光设置。短曝光可减少单行拖影，但不能消除不同行曝光中心错开的滚动快门形变。','',
        '### 噪声需要联合验证：计划与采集基础','',
        '用户补充强调相机噪点。本轮sigma=3/8的加性高斯噪声测试，主要对应高对比度目标；低对比度场景单独运行，不能据此认定短曝光、高增益或实际OV2640噪声已经验收。以下为下一阶段计划，尚未作为已完成测试计数。',
        '对跟踪更直接的指标是轮廓法向定位误差。局部一阶近似为sigma_edge≈sigma_intensity/|法向亮度梯度|；低对比度、离焦和拖影削弱梯度时，同样灰度噪声会带来更大的边界误差。边缘误差进一步影响球心、半径/深度，并经差分放大为速度和加速度误差。实际像素相关性、量化和ISP会让该近似失效，需用保存的边缘和真值验证。',
        '合成联合测试建议先交叉目标对比度（1.0/0.35/0.18）、加性噪声sigma（0/3/8/16灰阶）、静止/平滑运动/快速运动及多个独立种子，再挑选低对比度加噪声的困难组合加入离焦、短曝光与遮挡。噪声强度仍是压力参数，不对应实际模拟增益或电子读出噪声；信号相关噪声、固定图样、坏点及行噪声需独立建模和标记。',
        '实拍基础：在最终800×600 RGB565与固定ISP配置下，记录曝光、增益和照明；分别采集遮光帧、多个亮度的均匀静态画面、真实球静止与已知运动序列。每档可先留存约200帧，估计均值、时域波动、固定图样、坏点及行列/时间相关性。重点标定处理后图像对跟踪的等效噪声；仅凭RGB565输出不强行反推传感器原生电子噪声。自动曝光、增益、白平衡或时域降噪如无法锁定，应记录其变化并分组评估。',
        '软件上先比较无去噪与轻量空间去噪，同时查看轮廓有符号偏差、半径/深度误差、观测覆盖率和耗时；时域去噪还需检查运动拖影与相位滞后。观测权重与边缘阈值可根据实测噪声和局部梯度调整，避免全图统一edge_sigma掩盖场景差异。增加稳定照明与选择曝光/增益需一起验证，提亮输出不能替代足够的有效光子信号。','',
        '### 遮挡、相似目标与重捕获','']
    for name in ['occlusion','similar_ball_replacement']:
        r=cases[name];lines.append(f'- {name}：目标完全遮挡{r["hidden_frames"]}帧，其中误接受为新观测{r["hidden_accepted"]}帧；半遮挡{r["partial_frames"]}帧，接受{r["partial_accepted"]}帧。重新可见后的连续5帧、≤2mm观测恢复记录：{r["recovery"]}。')
    lines+=['','相似球替代场景故意在目标隐藏时，放入外观相同且停在目标最后附近位置的第二个球。此时高NCC、完整球形和低拟合残差都不能证明目标身份。完全相同的外观替代存在视觉不可辨识性；需要机械范围/控制状态或可区分外观作为额外信息，不能靠放宽圆弧门槛解决。','',
        '### 时间戳对照','']
    for name in ['clean_rgb565_ffv1','video_pts_control']:
        r=cases[name];lines.append(f'- {name}：最大帧参考时间偏差 {r["maximum_reference_time_error_s"]*1e6:.1f} μs；速度RMSE {value(name,"posterior_velocity_m_s","rmse",1000)} mm/s，加速度RMSE {value(name,"posterior_acceleration_m_s2","rmse")} m/s²。')
    lines+=['','主测试显式输入90 kHz合成计数器，每帧3000 tick，避免Matroska毫秒级PTS量化混入导数误差；初步探测的严格时刻检查发现了这一差别，因此修正测试时间基准并保留视频PTS负对照。合成计数器不等于已经测得真实曝光映射，元数据仍将曝光映射标为unknown。生产跟踪器的视频回退逻辑本轮未修改。','',
        '## 建议改进、证据与所需基础','',
        '| 优先级与改进 | 本轮依据 | 需要的改进基础 | 验证方式 |','|---|---|---|---|',
        '| P0：安装标定与尺度误差预算 | 前轮球径/焦距误差2%可产生约7mm位置偏差；本轮轮廓半径偏差也影响深度 | 实际800×600读出窗口、固定对焦后的内参/畸变；实测球径及不圆度；相机与机械参考系外参和标定不确定度 | 标定拟合与独立距离/位置检验分开，保留全视场残差图；留出尺量点或编码器位置 |',
        '| P0：相似目标关联与安全失锁条件 | 球形与高模板分数不能证明目标身份 | 相机到滑槽的机械范围、同步倾角/控制状态、允许速度加速度；必要时可区分球体颜色/纹理；干扰目标实拍 | 目标隐藏、第二球进入、交叉、重捕获均统计错误身份接受率，不只统计拟合成功率 |',
        f'| P0：限制拖影，明确曝光时刻与滚动读出 | 此快速轨迹15/30ms曝光准确观测率仅{cases["fast_exposure15ms"]["full_accurate_rate_2mm"]:.1%}/{cases["fast_exposure30ms"]["full_accurate_rate_2mm"]:.1%}；PTS对照也揭示时间基准影响 | 足够照明、实测曝光/增益与行周期、帧事件到参考行曝光中心偏移；锁定或记录自动曝光；去畸变像素对应的原始行映射 | 先扫曝光与照明/SNR，再以闪光/LED测同步；有可靠时序后比较曝光积分/C(t_row)模型，覆盖上下行及不同方向速度 |',
        '| P1：背景边缘抑制和轮廓定位偏差 | 轨道背景提高XYZ误差并改变条件椭球覆盖率 | 相似边缘、轨道、真实反光/低对比度样本；保存原始边缘与轮廓真值；实际PSF/量化信息 | 基于法向、亮暗支持、跨角度一致性或显式轮廓图像模型；保留当前算法作对照，检查偏差与覆盖率 |',
        '| P1：噪声权重与协方差一致性 | 当前edge_sigma并非实测；不同场景的覆盖率不同 | 多随机种子、重复静止/已知运动实拍；边缘相关性、像素噪声和标定误差模型 | 按场景报告NEES/NIS与覆盖率，考虑相关误差或经验协方差；不能仅增大sigma掩盖误关联 |',
        '| P1：静止/运动模式与变向响应 | 导数滤波改善噪声，但静止时外推可能劣于保持；前轮平滑候选伴随更长反向恢复时间 | 滑槽长度/倾角范围、球体运动上限、控制周期；静止/极慢/突变/制动独立轨迹和可靠观测协方差 | 比较静止模式、自适应jerk或多模型滤波，同时报告慢动误判、静止抖动、变向恢复和预测，保留默认基线 |',
        '| P1：短弧下可观测性与输出分级 | 当前至少200°覆盖，半遮挡仍拒绝 | 真实球径先验、半径变化范围、可见弧角/方向、机械软约束；遮挡物边缘数据 | 区分可定位中心与可估深度，按方向输出协方差/有效性；独立扫弧角和遮挡方向，避免靠降低门槛冒充三维可观测 |',
        '| P1：发布时间预测与尾延迟 | 前轮算法P95约4ms但存在约107ms尾值 | FPGA事件与Jetson单调时钟的对应关系、采集/传输/排队日志、丢帧策略；真实Orin功耗与运行环境 | 最新帧队列、按实际dt传播、预测到结果使用时刻；测量采集到使用的P95/P99/最大延迟 |',
        '| P2：模板亚像素与外观更新 | 当前NCC整数峰误差大于最终轮廓中心误差 | 峰邻域/多峰统计，尺度和外观变化样本，明确模板污染条件 | 作为定位/关联改进测试，先确认是否改善最终误差和失锁，避免只优化模板峰数字 |','',
        '这些项目为建议，尚未承诺某个实物精度阈值。实现优先级应结合最终控制允许的位置/速度误差、运动上限和反馈延迟确定；当前数据足以准备诊断与合成对照，实物标定、读出时序和板端性能仍需相应硬件数据。','',
        '## 复现与数据','',
        '```powershell',r'.\build-v2.ps1',
        'python v2/tests/test_stage_metrics.py',
        'python v2/tools/test_sphere_stages.py --output v2/results/sphere-stage-study',
        'python v2/tools/check_exposure_quadrature.py --output v2/results/sphere-stage-study/exposure-convergence',
        'python v2/tools/write_stage_report.py --study v2/results/sphere-stage-study','```','',
        '生产程序附加`--diagnostics`时写出sphere_diagnostics.csv和sphere_edges.csv。离线评估再写stage_errors.csv。诊断开关不参与状态更新，已核对同一输入下所有非计时输出逐字段相同。诊断日志有额外开销；algorithm/result_ready计时在诊断输出前取得，iteration包含诊断写入，CSV最终发布时刻仍未作为端到端延迟测量。压力测试期间还有CPU渲染任务，本轮不据此声称性能提升或退步。','',
        '原始数据：[结果JSON](results.json)、[检查记录](checks.json)、[场景与成像假设](fixtures/manifest.json)。每个runs目录保存原生CSV、边缘、诊断和逐帧误差；每个fixtures目录保存视频和真值。']
    convergence=out/'exposure-convergence/convergence.json'
    if convergence.exists():
        audit=json.loads(convergence.read_text());changes=audit['changes_17_to_33']
        maximum=max(x['displacement_17_to_33_m'] for x in changes if x['displacement_17_to_33_m'] is not None)
        stable=sum(x['acceptance_17_equals_33'] for x in changes)
        position=lines.index('## 建议改进、证据与所需基础')
        lines[position:position]=['## 曝光积分的数值近似边界','',
            '另取15/30 ms曝光下各5个时刻，以5、17、33个等时间段中点样本分别生成图像，共30个单帧探针。每个探针给定真实初始搜索位置，隔离积分与边缘拟合影响；它不是完整时序跟踪率对照，不能与主表直接合并。',
            f'17→33样本时，10组中的{stable}组保持相同接受判定；候选拟合中心变化最大约{maximum*1000:.3f} mm（包含被拒绝的拟合候选）。长曝光在高采样下仍导致明显模型失配，但积分细化仍会改变部分边缘定位与接受判定。',
            '因此主表的5样本曝光场景应解释为离散成像压力测试，不能据其百分比指定实机曝光上限。下一步需要更高采样的全轨迹收敛检查，再结合实测PSF、曝光与读出时序验证；目前只支持“长拖影需要优先处理”的方向性结论。',
            '[逐项数值近似检查](exposure-convergence/convergence.json)','']
    latency=out/'loaded-latency-control/comparison.json'
    if latency.exists():
        control=json.loads(latency.read_text())
        new=[r['algorithm_ms']['p95'] for r in control['records'] if r['name']=='current']
        old=[r['algorithm_ms']['p95'] for r in control['records'] if r['name']=='frozen']
        position=lines.index('## 建议改进、证据与所需基础')
        lines[position:position]=['## 满载干扰下的延迟记录；空载待验证','',
            '原7组球体回放的精度指标与冻结版本相同。用户确认测试期间正在运行游戏，GPU核心基本满载；本轮P95约12–14 ms是共享满载干扰下的记录，不能据此判定独占运行时算法不达标。原验证器P95<10 ms条件在该负载下未满足，原始结果保留。10 ms属于内部软件测试预算，并非已确认的整机验收标准；30 FPS帧周期约33.3 ms，吞吐能力和采集到使用的端到端延迟应分别验收。',
            f'在测试结束后整卡仍有约95%负载。随后按“冻结、当前、当前、冻结”的顺序对同一视频和配置做对照，各轮开始前整卡利用率97–99%。当前版本P95为{new[0]:.2f}/{new[1]:.2f} ms，冻结旧程序为{old[0]:.2f}/{old[1]:.2f} ms，两者均超过10 ms。',
            '这支持共享GPU负载影响耗时的判断，没有证据可将本次门槛失败归因于新增诊断；也不等于已经完成空载性能或Orin性能验收。未停止用户其他程序。需要在明确负载条件下重测，保留尾延迟与端到端时序测量。',
            '[同负载版本对照](loaded-latency-control/comparison.json)','']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(out/'REPORT.md')


if __name__=='__main__':main()
