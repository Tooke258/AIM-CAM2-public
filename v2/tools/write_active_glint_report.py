"""Build a dated, reproducible active-glint feasibility report and scientific figure."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from track_active_glints import rig_from_metadata
from glint_geometry import forward


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--fixtures',type=Path,required=True);a=p.parse_args();out=a.study.resolve()
    native=json.loads((out/'verified-cuda/results.json').read_text());reference=json.loads((out/'verified-python/results.json').read_text())
    audit=json.loads((out/'audit/checks.json').read_text());sensitivity=json.loads((out/'sensitivity.json').read_text())
    probe=json.loads((out/'renderer-probe/evaluation.json').read_text());geometry=json.loads((out/'geometry/geometry-checks.json').read_text())
    assert len(native['cases'])==len(reference['cases'])==96
    exe=Path(__file__).resolve().parents[1]/'build/Release/ball_tracker_glint.exe';sha=hashlib.sha256(exe.read_bytes()).hexdigest()
    assert native['executable_sha256']==audit['executable_sha256']==sha
    test_log=(exe.parents[1]/'Testing/Temporary/LastTest.log').read_text(errors='replace')
    assert test_log.count('Test Passed.')==7 and 'Test Failed.' not in test_log
    (out/'ctest.log').write_text(test_log,encoding='utf-8')
    peer={(r['folder'],r['video']):r for r in reference['cases']};max_center_difference=max_pixel_difference=0.
    for case in native['cases']:
        key=(case['folder'],case['video']);other=peer[key];assert case['input_sha256']==other['input_sha256'] and case['accepted']==other['accepted']
        n=list(csv.DictReader((out/'verified-cuda/runs'/key[0]/Path(key[1]).stem/'glints.csv').open()))
        r=list(csv.DictReader((out/'verified-python/runs'/key[0]/Path(key[1]).stem/'glints.csv').open()))
        assert [v['accepted'] for v in n]==[v['accepted'] for v in r]
        for x,y in zip(n,r):
            if x['accepted']!='1':continue
            max_center_difference=max(max_center_difference,max(abs(float(x[f'camera_{axis}_m'])-float(y[f'camera_{axis}_m'])) for axis in 'xyz'))
            max_pixel_difference=max(max_pixel_difference,max(abs(float(x[name])-float(y[name])) for name in ['p1x','p1y','p2x','p2y']))
    assert max_pixel_difference<.01 and max_center_difference<1e-5
    rows=native['cases'];np_cases=[r for r in rows if r['video']=='V01_np_clean.mp4'];total=sum(r['frames'] for r in rows);accepted=sum(r['accepted'] for r in rows);accurate=sum(r['accurate_frames_2mm'] for r in rows)
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    folder=a.fixtures/'topview_10cm_d1cm_day_tilt30_pitch10';rig=rig_from_metadata(folder);g=np.loadtxt(folder/'ball_track.txt',encoding='utf-8-sig')[90];c=rig['rotation']@(g[2:5]-rig['origin']);expected=forward(c,.01,rig['lights'],rig['k']);middle=expected.mean(0)
    for ax,name,title in [(axes[0,0],'analytic_sphere','Full scene / analytic sphere'),(axes[0,1],'isolated_leds','LED-only control / same sphere and image gain')]:
        image=cv2.cvtColor(cv2.imread(str(out/'renderer-probe'/(name+'.png'))),cv2.COLOR_BGR2RGB);record=next(r for r in probe['cases'] if r['name']==name)
        observed=np.array(record['measured_points']);ax.imshow(image);ax.scatter(*expected.T,marker='x',c='cyan',s=80,label='Exact point-source prediction');ax.scatter(*observed.T,facecolors='none',edgecolors='lime',s=95,label='Measured bright blob')
        ax.set_xlim(middle[0]-45,middle[0]+45);ax.set_ylim(middle[1]+42,middle[1]-42);ax.set_title(title+f"\nSingle-pose 3D error {record['center_error_mm']:.2f} mm");ax.legend(fontsize=7,loc='lower left')
    for name,label in [('topview_10cm_d1cm_glint','night'),('topview_10cm_d1cm_day_full','day full'),('topview_10cm_d1cm_day_pitch45','pitch 45'),('topview_10cm_d1cm_day_tilt30_pitch10','tilt 30 / pitch 10')]:
        rows_trace=list(csv.DictReader((out/'verified-cuda/runs'/name/'V01_np_clean/glints.csv').open()));truth=np.loadtxt(a.fixtures/name/'ball_track.txt',encoding='utf-8-sig')
        error=[(float(r['camera_z_m'])-(.2-g[4]))*1000 if r['accepted']=='1' else np.nan for r,g in zip(rows_trace,truth)]
        axes[1,0].plot(truth[:,1],error,label=label)
    axes[1,0].set(xlabel='Time (s)',ylabel='Signed depth error (mm)',title='Unpolarized videos; gaps are rejected observations');axes[1,0].grid(alpha=.2);axes[1,0].legend(fontsize=8)
    for z in [.1,.251,.5]:
        selected=[r for r in sensitivity['cases'] if r['radius_m']==.01 and r['depth_m']==z]
        line,=axes[1,1].loglog([r['baseline_m']*1000 for r in selected],[r['depth_sigma_mm'] for r in selected],'-',label=f'Z={z*1000:g} mm')
        for r in selected:axes[1,1].scatter(r['baseline_m']*1000,r['depth_sigma_mm'],edgecolors=line.get_color(),facecolors=line.get_color() if r['resolvable_current_gate'] else 'none',s=45)
    axes[1,1].plot([],[],'o',color='gray',markerfacecolor='none',label='Gap <=3 px: current gate rejects')
    axes[1,1].set_xticks([20,40,80,160,500],labels=['20','40','80','160','500']);axes[1,1].xaxis.set_minor_formatter(ticker.NullFormatter())
    axes[1,1].set(xlabel='LED center baseline (mm)',ylabel='Conditional depth sigma (mm)',title='R=10 mm; assumed independent 0.1 px / coordinate');axes[1,1].grid(alpha=.2);axes[1,1].legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'active-glint-study.png',dpi=150);plt.close(fig)
    timing=list(csv.DictReader((out/'timing/glints.csv').open()))[10:]
    latencies={name:dict(p50=float(np.quantile([float(r[name]) for r in timing],.5)),p95=float(np.quantile([float(r[name]) for r in timing],.95)),max=float(max(float(r[name]) for r in timing))) for name in ['process_ms','gpu_ms','solve_ms','decode_ms']}
    verification=dict(execution='PASS',native_cases=96,frames=total,python_cases=96,ctest_passed=7,geometry_reference=geometry['status'],
        executable_sha256=sha,maximum_reference_center_difference_m=max_center_difference,maximum_reference_pixel_difference=max_pixel_difference,
        accuracy_promoted=False,latency_qualification='One PC clip, 110 frames after first 10; no real capture or Orin acceptance',timing_ms=latencies,negative_and_timestamp=audit)
    (out/'VERIFICATION.json').write_text(json.dumps(verification,indent=2))
    text=['# 主动双高光定位：首版几何、CUDA原型与视频审核','',
        '**实际应用条件更新：** 用户确认钢球始终在视野内、沿固定直线运动；对角倾斜素材为渲染坐标错误，保留作压力记录。本文混合素材与自由XYZ原型指标不代表该条件下的验收结果。见 [固定直线约束更新](ACTIVE_GLINT_CONSTRAINTS.md)。','',
        '**输入质量补充：** pitch45有效几何工况已确认有网格球高光消失伪影；解析球修正版恢复120/120观测。本文原输入统计保留为历史记录，不能单独归因为算法检测能力。见 [45°组渲染修复](PITCH45_RENDER_REPAIR.md)。','',
        '日期：2026-11-04。主线改为摄像头附近主动光源在镜面球上形成的高光几何定位。已实现独立的 `ball_tracker_glint` C++/CUDA 原型和 Python 几何参考。**几何数值验证通过，部分视频可连续定位；当前整体误差与跟踪率尚未达标，不作为稳定控制基线推广。**','',
        f'本轮96段视频、{total}帧，接受{accepted}帧（{accepted/total:.1%}）；“接受且三维误差≤2mm”共{accurate}帧（{accurate/total:.1%}）。接受率、准确率分别报告。所有米制结果以预设参数和合成轨迹为条件，不能解释为实物精度。','',
        '![单帧成像控制、深度误差与灯间距灵敏度](active-glint-study.png)','',
        '## 项目架构与当前边界','',
        'FPGA采集/时间戳 → GPU高光候选与亚像素质心 → 双点关联与近场几何 → 相机坐标XYZ与条件协方差 → 通用米制运动滤波 → 滑槽坐标状态/预测 → 后续RL电机控制。',
        '当前新增程序完成高光候选、关联和逐帧XYZ观测，接入既有严格时间戳模块；小矩阵几何在CPU运算，GPU仅返回最多16条候选记录（656 bytes/帧）。未对球轮廓、球纹理做匹配。首帧由元数据给出人工种子，此后跟踪不读取真值。',
        '新分支尚未接入通用XYZ速度/加速度滤波、运动状态下的槽坐标变换、控制时刻预测或RL输出。内部二维亮点速度仅用于搜索窗口预测，不能当成已验收的球体运动学状态。旧轮廓程序保留为对照。',
        '相机和LED应组成刚性光学基座。相机与滑槽角度解耦时，用标定/编码器建立槽坐标变换；若LED跟随滑槽而相机不动，LED在相机系的位置也必须随角度更新。','',
        '## 几何定义与近似适用范围','',
        '在校正后的相机坐标系中，光心O=(0,0,0)，球心C，已知半径R，已知光源中心L₁、L₂。反射点Pᵢ=C+Rnᵢ，满足：','',
        r'\[n_i=\operatorname{normalize}\left(\frac{L_i-P_i}{\|L_i-P_i\|}+\frac{-P_i}{\|P_i\|}\right),\quad p_i=\pi(KP_i).\]','',
        '实际解算保留p₁、p₂的四个坐标，拟合C的三个参数；m、d用于分析、初始化与诊断。仅以d查深度表会忽略横向位置、姿态和实际光源位置的耦合。一个高光只能提供位置约束，当前实现要求两点共同通过才产生新的XYZ观测。',
        'B表示两灯中心的完整间距，f为像素焦距，Z为球心光轴深度。在轴上、灯位于光心平面、B/Z较小时，保留有限球径的一阶基线近似是：','',
        r'\[d\approx\frac{fRB}{2Z(Z-R)},\quad Z\approx\frac{R+\sqrt{R^2+2fRB/d}}2.\]','',
        r'进一步在Z远大于R时，\(d\approx fRB/(2Z^2)\)。此时\(\sigma_Z\approx Z\sigma_d/(2d)\)，但本轮表格使用完整模型雅可比，不把远场近似当实测精度。',
        '对称性还可加强：若球心始终位于穿过光心、垂直灯基线的对称平面内，理想相同点光源与校正针孔模型的高光中点可精确对齐球心投影。仅满足“基线垂直运动方向”还不足以保证球心落在该平面；安装横向偏移、畸变、有限光源及亮斑质心偏差会破坏等式。',
        '近场模型用相机、灯与球心张成的平面求唯一可见受照镜面点，再最小化图像重投影误差。通过独立的入射射线反射验证与无噪声反解检查，覆盖近场、离轴、不同球径/基线；这些是数值验证。','',
        '## 素材与源码核对','',
        '- 共发现252段MP4。8个带双灯元数据的批次提供本轮96段输入（6种偏振×clean/noise）；差分噪声图、带十字叠加视频和缺少双灯参数的旧批次不进入本轮定位误差统计。',
        '- 用户确认当前球半径10mm、灯间距500mm、发光球半径10mm等均为可行性预设，实际安装待定。平直批次球心深度约251mm，目录名“10cm/d1cm”不作为参数来源。',
        '- 原脚本为路径追踪镜面金属代理（常数eta=0.06、k=4），不能视为实测钢材。双灯、环境HDR、槽与标记反射都真实参与该合成场景。',
        '- 源相机实际采样光线验证：数组整数像素中心下K的主点为(399.5,299.5)，f≈866.0254px。原十字叠加使用(400,300)和f=866；本轮用正确数组坐标，未把叠加十字当像素真值。',
        '- 源脚本逐帧以S0的95百分位归一、gamma 1/2.2并裁切，再加LDR高斯噪声与H264压缩。本轮不是固定曝光/光子噪声/OV2640 RGB565验收。',
        '- 现有solve_glint.py将指向光源的向量代入了相反符号的反射形式；新实现使用独立反射方程，没有沿用其反射点或漂移数值。',
        '- V06由(S0+S3)/2生成，是理想圆偏振检偏结果；它与摄影CPL的完整线偏振片＋波片安装效果不等同。','',
        '## 未偏振clean视频结果','',
        '三维位置P95仅统计接受观测的帧；漏帧和≤2mm准确率均以全部120帧为分母。','',
        '| 批次 | 接受/120 | ≤2mm/120 | 位置P95 mm | 中点误差P95 px |','|---|---:|---:|---:|---:|']
    for r in np_cases:
        text.append(f"| {r['folder']} | {r['accepted']} | {r['accurate_frames_2mm']} | {r['position_error_m']['p95']*1000:.3f} | {r['midpoint_error_px']['p95']:.3f} |")
    worst=max(rows,key=lambda r:(r['position_error_m']or{}).get('p95',-1))
    text+=['',f"最差条件误差案例为{worst['folder']}/{worst['video']}：只接受{worst['accepted']}/120帧，接受帧位置P95为{worst['position_error_m']['p95']*1000:.2f}mm。偏振可能削弱需要检测的主动高光；不能把所有偏振版本都解释成同样可用的定位输入。",'',
        '## 误差归因：亮点被找到也可能偏','',
        '在tilt30/pitch10第90帧，保持相机、灯、位置和金属参数，比较原OBJ与解析球；再做去掉环境、槽、标记的联合控制，并保持完整场景的归一化尺度。','',
        '| 单帧控制 | 高光1/2偏差px | 三维位置误差mm |','|---|---:|---:|']
    for r in probe['cases']:text.append(f"| {r['name']} | {r['glint_errors_px'][0]:.3f}/{r['glint_errors_px'][1]:.3f} | {r['center_error_mm']:.3f} |")
    text+=['','原OBJ换解析球仍约6mm；去掉环境、槽和标记后降至约0.23mm。这支持继续处理重叠反射、遮挡/成像与亮斑关联偏差，不能据此单独归罪于某一种环境反射或槽遮挡。控制仅一个位置、1024spp、一个种子，未证明渲染收敛，也不是完整光源尺寸/PSF误差分解。',
        '完整场景里拟合RMS可仅约0.15px，三维误差仍约6mm。重投影残差、接受观测与真实位置精度必须分别评价。','',
        '## 紧凑安装的深度灵敏度','',
        '下表为R=10mm、Z=251mm、f≈866px、轴上点光源的完整模型计算。假设每个高光的每个坐标独立σ=0.1px；不含球径、内参、LED位置、曝光和亮斑系统偏差。','',
        '| 两灯间距mm | 两点间距px | 条件深度σ mm | 严格远场式反推Z偏差mm |','|---:|---:|---:|---:|']
    for r in sensitivity['cases']:
        if r['radius_m']==.01 and r['depth_m']==.251:text.append(f"| {r['baseline_m']*1000:g} | {r['gap_px']:.3f} | {r['depth_sigma_mm']:.3f} | {r['far_depth_bias_mm']:.3f} |")
    text+=['','当前原型要求两点至少相隔3px；20/40mm基线在此工作距离下未满足该门槛。缩短工作距离、提高有效像素焦距/分辨率、增大合理基线或提高亮点定位质量均可改变条件；参数仍需结合视野、实际球径、亮斑尺寸与机械空间选取。500mm预设的可行性不能直接等同于镜头旁紧凑安装可行。',
        'sensitivity.json另列球半径、灯基线、焦距各偏大1%时的深度偏差。实际系统必须标定LED相对相机入瞳/光心的位置、球半径与内参/畸变。','',
        '## CUDA、时间与缺测审核','',
        '- GPU处理局部ROI中的背景分位数、亮点连通分量与加权质心；每窗最多8候选，最多8对进入近场拟合。CPU保留双精度小矩阵求解。当前原型仍需首帧种子，长遮挡后的全局重捕获未实现。',
        '- JSON rig可提供4/5/8个Brown畸变系数，求解前只校正两个点。原始点继续用于ROI预测；条件协方差目前按校正域0.1px假设计算，未传播真实标定不确定度和畸变噪声。鱼眼模型未实现。',
        f'- Python参考与CUDA在全部96段上接受掩码一致；最大亮点差{max_pixel_difference:.3g}px，最大XYZ单坐标差{max_center_difference:.3g}m。这是实现一致性，不是硬件精度。',
        '- 空白120帧、单点遮挡8/30帧时均没有在缺少两真实高光期间接受XYZ；短遮挡在第38帧恢复，长遮挡未恢复。仅是这些控制条件的结果，不是复杂环境误检率上界。',
        '- 大于2^53的uint64帧时钟完整保留；使用18000000000000000000起始值、90kHz、3000 ticks/帧回放，与视频PTS的XYZ一致。曝光映射未知时exposure_time_valid仍为0。ROI预测按时间间隔更新；尚无逐高光滚动快门补偿。',
        '- CTest共7项通过，包括新增近场反射/反解与点畸变校正；Python另作5组独立反射/反解和远场斜率检查。','',
        f"PC单片段抽样（前10帧后110帧）：处理P95 {latencies['process_ms']['p95']:.3f}ms，GPU上传/候选/回传P95 {latencies['gpu_ms']['p95']:.3f}ms，解码P95 {latencies['decode_ms']['p95']:.3f}ms。处理不含解码和CSV写出；采集、曝光、传输、Jetson及控制链路未包含，未作部署延迟验收。","",
        '## 下一阶段与必需基础','',
        '1. 优先确定可安装的球径、相机距离/内参和LED基线，让两点在整个轨迹与槽角范围内可分辨，并按完整雅可比选择布局。保持相机和LED刚性关系。',
        '2. 固定曝光并控制饱和，评估窄带可见光/匹配滤光、主动光编码或同步采样对环境反射的区分。波段需匹配相机与镜头透过率。交替照明若跨帧采样，必须使用各自时间戳和运动补偿；不能将异时亮点直接当同一位置。',
        '3. 改进有限发光面、PSF与饱和亮斑的定位模型，保留亮斑面积、形状、饱和度和竞争候选；用未参与调参的轨迹/布光验证。可评估第三颗非共线LED增加冗余和关联检查，仍需检验遮挡、亮点分离和基线灵敏度。',
        '4. 用独立已知球心位置标定R、K/畸变与LED位姿，校验有限光源等效中心与亮斑系统偏差；原型的0.1px假设不能代替真实质心噪声测量。',
        '5. 将XYZ观测及其可信协方差接入通用CVA滤波，再评估速度、加速度与控制时刻预测。缺测期间预测与真实观测分开标记，补长遮挡重捕获。',
        '6. 核对真实曝光中心、行周期与高光所在行。两点位于不同读出行时有时间差；可评估尽量同一行的安装方向，或按逐点时间补偿。最后在Orin Nano Super及FPGA采集链上验收。','',
        '## 复现','',
        '从仓库根目录，先构建CUDA OpenCV目标，再运行批量审核；每次会写出明确的rig、命令、输入哈希与原始CSV。离线工具依赖见requirements-active-glint-study.txt；Python/OpenCV只用于测试，原生程序不依赖Python OpenCV。','',
        '```powershell',
        './build-v2.ps1',
        'python v2/tools/check_glint_geometry.py --output v2/results/active-glint/geometry',
        'python v2/tools/analyze_glint_sensitivity.py --output v2/results/active-glint/sensitivity.json',
        'python v2/tools/benchmark_active_glints.py --fixtures test_video --output v2/results/active-glint/cuda --backend cuda',
        'python v2/tools/benchmark_active_glints.py --fixtures test_video --output v2/results/active-glint/python --backend python',
        '```','',
        '原生入口：`v2/build/Release/ball_tracker_glint.exe --input VIDEO --rig RIG.json --output DIR`，可选`--timestamps CSV --timing-profile JSON`。rig内使用米、像素以及相机右/下/前坐标，字段包括radius、k、lights、seed、width、height及可选distortion。',
        '当前渲染源目录由用户提供：`C:/Users/USER/private-archive/chats/2026-11-01/new-chat/pol_scene`。本轮只读原脚本/资产，未修改原视频。renderer-probe/manifest.json保留源脚本/OBJ/HDR哈希；源码与视频属于不同修订批次的可能性仍需结合原始生成记录核对。',
        f'可执行文件SHA256：`{sha}`。原始结果见verified-cuda、verified-python、audit、geometry、renderer-probe、sensitivity.json及VERIFICATION.json。',
        '- [Mitsuba针孔相机定义](https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_sensors.html#perspective-pinhole-camera-perspective)',
        '- [近场点光源与球面几何标定研究](https://www.sciencedirect.com/science/article/pii/S0030399224010156)','']
    (out/'REPORT.md').write_text('\n'.join(text),encoding='utf-8');print(out/'REPORT.md')


if __name__=='__main__':main()
