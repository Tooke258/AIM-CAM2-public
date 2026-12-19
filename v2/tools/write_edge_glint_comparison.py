"""Build a coverage-aware report from completed matched-input replay traces."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from comparison_metrics import aggregate, describe, paired


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def number(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--archive-docs',type=Path,help='Also archive the small report artifacts in repository docs')
    args=parser.parse_args()
    source=args.results.resolve(); raw=source.parent; out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    data=json.loads(source.read_text(encoding='utf-8')); records=data['records']; manifest=data['manifest']
    pick=lambda mode,model:[r for r in records if r['mode']==mode and r['position_model']==model]
    modes=['legacy','local','consensus','glint'];models=['xyz','bearing']
    names=dict(legacy='旧默认边缘',local='旧局部边缘实验',consensus='旧多候选边缘实验',glint='主动双高光')
    assert len(records)==56 and len({(r['case'],r['mode'],r['position_model']) for r in records})==56
    executions=json.loads((raw/'executions.json').read_text()); assert len(executions)==28
    inputs={};timing={m:{'native':[],'staged':[]} for m in modes}
    for run in executions:
        command=json.loads((raw/Path(run['trace']).parent/'command.json').read_text())
        video=Path(command[command.index('--input')+1])
        if digest(video)!=run['input_sha256']:raise ValueError('Input hash mismatch')
        inputs.setdefault(run['case'],set()).add(run['input_sha256'])
        trace=list(csv.DictReader((raw/run['trace']).open()))
        rec=next(r for r in pick(run['mode'],'bearing') if r['case']==run['case'])
        assert len(trace)==len(rec['series'])==120
        for row,item in zip(trace[10:],rec['series'][10:]):
            native=float(row['process_ms']);timing[run['mode']]['native'].append(native)
            timing[run['mode']]['staged'].append(native+item['bearing_compute_ms'])
    assert len(inputs)==7 and all(len(v)==1 for v in inputs.values())
    # Check every output arm against the common input, frame IDs and timestamps.
    reference=pick('glint','bearing')
    for mode in modes:
        for model in models:paired(pick(mode,model),reference)
    summary={f'{m}_{p}':aggregate(pick(m,p)) for m in modes for p in models}
    timing_summary={m:{k:describe(v) for k,v in t.items()} for m,t in timing.items()}
    overlap=paired(pick('consensus','bearing'),reference)
    geometry=paired(pick('glint','xyz'),reference)
    baseline_overlap=paired(pick('legacy','bearing'),reference)
    assert baseline_overlap['common_frames']==0
    assert summary['glint_bearing']['accepted']==summary['glint_bearing']['frames']==840
    assert overlap['common_frames']==35 and geometry['common_frames']==840
    native_old=timing_summary['legacy']['native']['mean'];native_new=timing_summary['glint']['native']['mean']
    staged_new=timing_summary['glint']['staged']['mean']
    compact=dict(date='2026-11-04',scope='One physical synthetic trajectory; seven correlated input controls; not hardware precision.',
        manifest=manifest,aggregate=summary,consensus_bearing_common_frames=overlap,glint_geometry_common_frames=geometry,
        default_edge_common_frames=baseline_overlap,timing_ms=timing_summary,
        native_time_reduction_fraction=1-native_new/native_old,native_time_speedup=native_old/native_new,
        staged_compute_reduction_vs_default_native=1-staged_new/native_old,
        input_sha256={k:next(iter(v)) for k,v in inputs.items()},results_sha256=digest(source))
    (out/'SUMMARY.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'per_case.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['case','method','position_model','frames','accepted','accurate_2mm','mean_error_mm','p95_error_mm','native_mean_ms','staged_mean_ms'])
        for r in records:
            error=r['error_mm'] or {}
            writer.writerow([r['case'],r['mode'],r['position_model'],r['frames'],r['accepted'],r['accurate_2mm'],error.get('mean'),error.get('p95'),r['native_process_ms']['mean'],r['software_compute_ms']['mean']])
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(13,8.5),layout='constrained')
    fig.suptitle('Existing edges vs active glints | matched synthetic pitch-45 replay',fontsize=15)
    ax=axs[0,0];counts=[summary[f'{m}_bearing']['accepted'] for m in modes]
    bars=ax.bar(['Edge default','Edge local','Edge consensus','Glint + rail'],np.array(counts)/840*100,color=['#999999','#b7bdc9','#7c94b8','#158a88'])
    for b,n in zip(bars,counts):ax.text(b.get_x()+b.get_width()/2,b.get_height()+2,f'{n}/840',ha='center')
    ax.set(ylim=(0,116),ylabel='Accepted observations (%)',title='A. Availability (predictions excluded)')
    ax=axs[0,1];values=[overlap['old_error_mm']['mean'],overlap['new_error_mm']['mean']]
    bars=ax.bar(['Edge consensus + rail','Glint + rail'],values,color=['#7c94b8','#158a88'])
    for b,n in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,n+.008,f'{n:.4f}',ha='center')
    ax.set(ylim=(0,.44),ylabel='Mean position error (mm)',title=f'B. Same 35 accepted frames: {100*overlap["pooled"]["reduction_fraction"]:.2f}% lower')
    ax.text(.5,.96,'33 of 35 frames come from one noise control',transform=ax.transAxes,ha='center',va='top',fontsize=9)
    ax=axs[1,0];values=[geometry['old_error_mm']['mean'],geometry['new_error_mm']['mean']]
    bars=ax.bar(['Glint free XYZ','Glint + known rail'],values,color=['#b19865','#158a88'])
    for b,n in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,n+.025,f'{n:.4f}',ha='center')
    ax.set(ylim=(0,1.15),ylabel='Mean position error (mm)',title='C. Geometry contribution, same 840 frames')
    ax.text(.5,.96,'This is not an edge-to-glint gain',transform=ax.transAxes,ha='center',va='top',fontsize=9)
    ax=axs[1,1];values=[native_old,native_new,staged_new]
    bars=ax.bar(['Edge default\nnative','Glint\nnative','Glint + rail\nstaged sum'],values,color=['#999999','#158a88','#40a9a4'])
    for b,n in zip(bars,values):ax.text(b.get_x()+b.get_width()/2,n+.04,f'{n:.3f}',ha='center')
    ax.set(ylim=(0,2.65),ylabel='Mean compute time (ms)',title='D. Software compute; 770 timed frames per method')
    ax.text(.5,.86,'Decode / acquisition / staged file handoff excluded',transform=ax.transAxes,ha='center',fontsize=9)
    fig.savefig(out/'comparison.png',dpi=170);plt.close(fig)

    full=summary['glint_bearing']; err=full['error_mm'];p=overlap['pooled'];macro=overlap['case_balanced']
    tables=[]
    for mode in modes:
        for model in models:
            result=summary[f'{mode}_{model}'];error=result['error_mm'] or {}
            tables.append(f"| {names[mode]} | {'原XYZ' if model=='xyz' else '同一α/θ解算'} | {result['accepted']}/840 | {100*result['observation_rate']:.2f}% | {result['accurate_2mm']}/840 | {number(error.get('mean'))} | {number(error.get('p95'))} |")
    case_names=['无损8bit','H.264 CRF18','RGB565','RGB565+噪声，seed20261101','RGB565+噪声，seed73193','RGB565+高斯模糊σ0.6px','RGB565+高斯模糊σ1.0px']
    case_rows=[]
    for name,new,old in zip(case_names,reference,pick('consensus','bearing')):
        case_rows.append(f"| {name} | {old['accepted']}/120 | {number((old['error_mm'] or {}).get('mean'))} | {new['accepted']}/120 | {new['error_mm']['mean']:.4f} | {new['error_mm']['p95']:.4f} |")
    timing_rows=[]
    for mode in modes:
        t=timing_summary[mode]
        timing_rows.append(f"| {names[mode]} | {t['native']['mean']:.4f} | {t['native']['p95']:.4f} | {t['staged']['mean']:.4f} | {t['staged']['p95']:.4f} |")
    report=f'''# 边缘跟踪与主动双高光定位：同输入比较报告

日期：2026-11-04。对象：本仓库已有实现，单条修复后的45°倾角合成轨迹。本文所有精度结果都使用预设真值标定，不代表实物精度。

## 可以回答“平均提升多少”了吗

旧默认边缘方案没有通过自身置信度门槛的观测（0/840），主动双高光配合已知滑槽几何为840/840：**有效观测率提高100个百分点**。由于旧默认方案没有可用误差样本，**相对它的全局平均位置误差提升比例无法定义**，不能报告“误差降低100%”或无限倍。

在旧多候选边缘实验方案也接受的**同一35帧**上，双方采用相同α/θ滑槽解算，平均位置误差由**{overlap['old_error_mm']['mean']:.4f}mm降到{overlap['new_error_mm']['mean']:.4f}mm，降低{100*p['reduction_fraction']:.2f}%**，旧误差约为新误差的{p['error_ratio']:.2f}倍。这是当前能够给出的有条件精度比较；35帧中33帧来自一个噪声版本，覆盖范围很小，不能外推到全部工况。

新方案在全部840帧上的平均位置误差为**{err['mean']:.4f}mm**，RMSE为{err['rmse']:.4f}mm，P95为**{err['p95']:.4f}mm**，最大为{err['max']:.4f}mm。这里的“全部”是同一轨迹的7个相关输入版本，不是840个独立物理试验。

![同输入比较图](comparison.png)

## 测试对象和公平性

比较旧的`ball_tracker_sphere`轮廓/模板程序的legacy、local、consensus三种模式，以及`ball_tracker_glint`主动双高光程序。legacy为旧默认；另外两种是已有实验方案，未提升为默认方案。没有按输入版本重新调阈值。旧默认门槛保留至少200°圆弧、20内点、75%内点比例、0.65px残差上限等约束。

所有方法在每一输入版本中读取**同一个视频文件**，用SHA-256核验；不是分别转码后再比较。两边都得到同一个已知首帧姿态：旧方案初始化投影轮廓中心及等面积半径，新方案初始化理想双高光位置。后续真值只在运行完成后评估时使用。因此这不是自动发现目标或未知首帧的测试。

每段800×600、30FPS、120帧（4秒），共7版本、28次原生运行、每方法840帧。方法运行顺序轮换。所有方法使用同一组合成90kHz硬件格式时间戳，每帧3000tick，含大于2^53的uint64起始计数；曝光映射未知，没有宣称曝光时间已标定。

场景来自用户提供的Mitsuba工程，改用解析球体修复原网格导致的高光消失；原视频未覆盖。修复控制与依据见[PITCH45_RENDER_REPAIR.md](PITCH45_RENDER_REPAIR.md)。本报告只比较修复后的同输入结果，不混用旧损坏素材或其他历史场景的误差来计算提升。解析球替换也改变了轮廓表达，因此本结论针对修复后的共同场景。

物理预设：球半径10mm，两灯中心距500mm、发光球半径10mm；相机世界坐标(0,0,0.20)m，轨道枢轴在x/z平面为(0.006,−0.050)m，球心线法向偏移−1mm。视场为60°对角、fx=fy=866.0254px、cx=399.5、cy=299.5；没有额外镜头畸变。渲染器绕世界Y轴+45°对应本项目x水平/z向上的θ=−45°。这些都是可行性预设，不是实际装配尺寸。

原材质为固定复折射率金属导体代理，保留HDR环境反射、滑槽和有限面积灯。保留每帧S0的p95归一化、gamma1/2.2和裁剪；不是物理固定曝光的钢球/CMOS模型。S0为本次输入，未比较偏振方案。

## 指标定义

平均误差是有效观测的欧氏位置误差均值，P95是这些误差的95百分位；原XYZ使用三维相机位置，α/θ版本使用世界x/z位置。球固定在同一运动平面，真值的法向分量为零。未接受帧没有位置误差，记为空值，不填0。有效观测率分母始终为全部840帧；准确观测率另用“接受且误差≤2mm/全部帧”，2mm是本次统计阈值，不是已确认的硬件验收标准。

共同帧比较先取两方法都接受的帧，再分别求均值。误差降低率=1−新均值/旧均值；“倍数”指旧误差/新误差。默认以共同帧等权汇总。若仅把存在共同观测的3个输入版本等权，得到{100*macro['reduction_fraction']:.2f}%降低（旧{macro['old_mean_mm']:.4f}mm，新{macro['new_mean_mm']:.4f}mm），但其中两个版本各只有1帧，因此不作为主结论。无共同帧的4个版本没有被当作零误差纳入。

“同一α/θ解算”把旧方案的物理球心投影横坐标与新方案两个高光的横向中点，分别换算成视线角α，再与同一预设θ、相机位置、枢轴和球心线偏移求射线与运动直线交点。这样单独比较定位特征，不把新加入的轨道先验全部归功于高光检测。各方法仍继承原生接受门槛；没有把旧边缘算法重写成专用一维估计器。旧位置经过自身滤波，新高光为当前观测，二者不是完全同构的估计器。

## 全部结果

空白误差“—”表示没有有效样本。

| 方法 | 位置模型 | 有效观测 | 有效观测率 | 接受且≤2mm | 平均误差mm | P95 mm |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(tables)}

旧局部边缘只有2帧有效，误差很大，不适合用于稳定的提升比例估计。旧多候选边缘原XYZ误差较大，但同一35帧套用轨道几何后可降到亚毫米量级，说明约束本身也有显著作用。

### 分输入版本：双方使用同一α/θ几何

| 输入版本 | 旧多候选有效 | 旧条件均值mm | 新高光有效 | 新均值mm | 新P95 mm |
|---|---:|---:|---:|---:|---:|
{chr(10).join(case_rows)}

旧默认在7个版本中均为0/120。噪声为显示域每通道高斯σ=2.55/255，再做RGB565量化；这是明确强度的扰动，不是经OV2640实测拟合的光子/读出噪声。RGB565按R/B低3bit、G低2bit截断，以无损容器保存，两边读取相同解码像素。高斯模糊也是图像域控制，不等同于真实离焦点扩散函数，更不覆盖对焦呼吸、焦距变化、畸变变化或饱和光斑。

### 哪部分来自轨道几何

只在同一新高光检测器的840帧上，将自由XYZ改为α/θ轨道解算，平均误差由{geometry['old_error_mm']['mean']:.4f}mm降到{geometry['new_error_mm']['mean']:.4f}mm，降低{100*geometry['pooled']['reduction_fraction']:.2f}%。这量化的是**已知倾角和安装几何的收益**，不是“边缘→高光”提升率。自由XYZ通过高光间距估深，对间距偏差更敏感；轨道先验消除了一个自由度。

### 旧默认方案为什么没有有效观测

对无损清晰版本增加诊断回放：首帧124个边缘候选只有17个内点；第1帧111候选、49内点、约298.7°圆弧、0.604px残差，但内点比例未达75%。后续候选逐渐减少直至丢失。原因包括镜面环境反射干扰与轮廓拟合/置信度不匹配，不能把0有效观测解释为“完全看不到球”或“没有边缘像素”。

这是现有实现的失败，不证明所有边缘方案都做不到。专门结合一维运动线的轮廓估计、不同照明/涂层、重新标定阈值可能改善，但本次没有为了得到好看的比较数字调整旧门槛。当前结果支持把轮廓放到高光观测的辅助校验位置。

## 软件耗时

下表每方法770帧计时：每段去掉前10帧。原生process_ms来自现有程序的算法处理计时，不含视频解码、采集、结果写出和显示。分阶段计算和=原生计时+另次离线测得的Python α/θ几何计算时间，**不含CSV传递或进程调度，不能视为已集成的端到端延迟**。误差评估本身未计入。

| 方法 | 原生平均ms | 原生P95 ms | 分阶段计算和均值ms | 分阶段计算和P95 ms |
|---|---:|---:|---:|---:|
{chr(10).join(timing_rows)}

原生算法均值{native_old:.4f}→{native_new:.4f}ms，参考耗时降低{100*(1-native_new/native_old):.2f}%，约{native_old/native_new:.2f}倍处理速度。新方案加离线轨道计算的和为{staged_new:.4f}ms。旧默认大量拒绝观测，计算路径与成功跟踪时不同；不能把这个倍数当作保证。

PC为i5-12600KF/RTX4060Ti16GB，原生使用CUDA OpenCV4.13；测试开始GPU占用快照约29%，共享负载未受控，未停止用户应用。这里是单次回放的描述性软件数据，不是显卡空闲基准、Orin Nano Super实测，或30FPS真实采集到控制输出的验收。30FPS帧间隔约33.33ms，曝光、读出和链路等待仍需要硬件测量。

## 能支持的决定与下一步

当前证据支持继续以**主动双高光+已知轨道几何**为主线：本场景有效观测覆盖明显改善，共同有效帧上的精度也更好。它尚不支持宣称实际钢球已达到34μm精度或全部环境下100%跟踪。

1. 先把α/θ求交、动态倾角时间戳和状态滤波接入原生在线路径。现在的比较是原生检测加离线几何桥接；原生高光仍继承自由XYZ接受门槛，并要求两灯高光均可分离。
2. 拓展真正独立的工况：灯距/大小/亮度、球粗糙度、环境反射、轨道倾角/速度、局部遮挡、单灯失效和高光重叠；固定参数后在留出场景验证，避免只优化当前轨迹。
3. 采集真实OV2640钢球素材，测曝光/增益/饱和、光斑质心偏置、RGB565及传输影响；用实测数据拟合噪声和离焦模型。当前理想导体与逐帧归一化不覆盖这些因素。
4. 标定实际K/畸变、相机到枢轴位姿、球心线偏移、倾角编码器零位和时延，扫描误差预算；对焦锁定后重测像素→角度映射。当前结果使用精确预设参数，没有装配误差。
5. 位置验证通过后，再比较速度、加速度、下一帧预测与重捕获。本文没有这些项目的比较结论；当前单线/固定倾角测试也未覆盖动态倾角及载体运动。

## 复核与复现

原始结果保存在本机[verified原始目录]({raw.as_posix()}/)，含28次命令/日志/逐帧CSV、输入哈希、初始化与时间戳配置、完整results.json。[SUMMARY.json](SUMMARY.json)保存汇总与原始结果哈希；[per_case.csv](per_case.csv)保存56组分项统计。图表和正文从这些数据生成，没有手工填入精度值。计时几何桥接使用单独离线评估，因此重新评估时微小耗时会变化。

仓库脚本：`v2/tools/compare_edge_and_glint.py`运行同输入实验，`comparison_metrics.py`定义有缺测时的统计，`write_edge_glint_comparison.py`生成本报告。比较器的4项单元测试覆盖缺失基准、不相交接受掩码、版本权重差异及输入/时间不一致拒绝；这些测试验证统计口径，不是硬件精度证明。报告生成器同时核对输入哈希、帧数、时间对应和全部有效掩码。全数据相关，不提供虚假的独立样本置信区间。

在仓库根目录执行（路径按本机产物填写）：

```powershell
python v2/tests/test_comparison_metrics.py
python v2/tools/compare_edge_and_glint.py --fixture <修复素材目录> --glint-rig <高光配置JSON> --track-rig <滑槽配置JSON> --output <新结果目录>
python v2/tools/write_edge_glint_comparison.py --results <新结果目录>/results.json --output <报告目录>
```

已完成原生运行时可为第二条命令增加`--evaluate-only`，核验二进制与输入哈希后重新评估。图表/报告生成不运行检测器，不改变既有逐帧输出。
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    checks=dict(status='PASS',input_hash_groups=7,native_runs=28,result_arms=56,frames_per_method=840,
        common_consensus_frames=overlap['common_frames'],default_edge_precision_gain_defined=False,
        source_results_sha256=digest(source),artifact_sha256={name:digest(out/name) for name in ['REPORT.md','SUMMARY.json','per_case.csv','comparison.png']})
    (out/'verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    docs=Path(__file__).resolve().parents[1]/'docs'
    for filename in ['PITCH45_RENDER_REPAIR.md','pitch45-render-repair.png']:
        if (out/filename).resolve()!=(docs/filename).resolve():shutil.copy2(docs/filename,out/filename)
    if args.archive_docs:
        archive=args.archive_docs.resolve();archive.mkdir(parents=True,exist_ok=True)
        assets=archive/'data/edge-glint-comparison-20261104';assets.mkdir(parents=True,exist_ok=True)
        for name in ['SUMMARY.json','per_case.csv','verification.json']:
            shutil.copy2(out/name,assets/name)
        for name in ['glint-rig.json','track-rig.json','edge-profile.json','timestamps.csv','timing.json','manifest.json','executions.json']:
            shutil.copy2(raw/name,assets/name)
        shutil.copy2(out/'comparison.png',archive/'edge-glint-comparison.png')
        archived=report.replace('](comparison.png)','](edge-glint-comparison.png)')
        for name in ['SUMMARY.json','per_case.csv']:
            archived=archived.replace(f']({name})',f'](data/edge-glint-comparison-20261104/{name})')
        (archive/'EDGE_GLINT_COMPARISON.md').write_text(archived,encoding='utf-8')
    print(json.dumps(dict(output=str(out),checks=checks,native_mean_ms=[native_old,native_new],staged_glint_mean_ms=staged_new),indent=2))


if __name__=='__main__':main()
