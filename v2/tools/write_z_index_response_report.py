"""Summarize saved native Z tests and native-filter response traces."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import numpy as np
from comparison_metrics import describe
from study_rail_response import phase_lag


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--response',type=Path,required=True);p.add_argument('--native',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--archive-docs',type=Path);a=p.parse_args()
    response=a.response.resolve();native=a.native.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    study=json.loads((response/'results.json').read_text());verification=json.loads((native/'validation.json').read_text());q=study['selected_by_train_only']
    assert verification['status']=='PASS' and not study['default_config_changed']
    root=Path(__file__).resolve().parents[1]
    assert sha(root/'build/Release/rail_filter_replay.exe')==study['executable_sha256']
    assert sha(root/'build/Release/ball_tracker_glint.exe')==verification['executable_sha256']
    pairs=[]
    for case in study['design']['cases']:
        name=case['name'];truth=json.loads((response/'inputs'/(name+'-truth.json')).read_text())
        source=response/'inputs'/(name+'.csv');records=[r for r in study['results'] if r['case']==name]
        assert all(r['input_sha256']==sha(source) for r in records)
        old=list(csv.DictReader((response/f'{name}-q0.05.csv').open()));new=list(csv.DictReader((response/f'{name}-q{q:g}.csv').open()))
        assert len(old)==len(new)==len(truth['time_s'])
        for x,y,t in zip(old,new,truth['time_s']):assert abs(float(x['time_s'])-float(y['time_s']))<1e-12 and abs(float(x['time_s'])-t)<1e-12
        mask=np.array([x['derivatives_valid']==y['derivatives_valid']=='1' for x,y in zip(old,new)])
        metric={}
        for label,trace in [('baseline',old),('candidate',new)]:
            v=np.array([float(r['velocity_m_s']) for r,m in zip(trace,mask) if m]);acc=np.array([float(r['acceleration_m_s2']) for r,m in zip(trace,mask) if m])
            times=np.array(truth['time_s'])[mask];actual_a=np.array(truth['acceleration_m_s2'])[mask]
            frequency=float(case['kind'][4:]) if case['kind'].startswith('sine') else None;fit_mask=times>=2
            metric[label]=dict(velocity_mm_s=describe(abs(v-np.array(truth['velocity_m_s'])[mask])*1000),acceleration_mm_s2=describe(abs(acc-actual_a)*1000),
                acceleration_phase=phase_lag(times[fit_mask],acc[fit_mask],actual_a[fit_mask],frequency) if fit_mask.sum()>=20 else None)
        pairs.append(dict(case=name,frames=len(old),common_derivative_frames=int(mask.sum()),**metric))
    selected={r['case']:r for r in study['results'] if r['jerk_density']==q};baseline={r['case']:r for r in study['results'] if r['jerk_density']==.05}
    by_pair={r['case']:r for r in pairs};quiet=by_pair['train_static'];sine=by_pair['holdout_sine035']
    reduction=1-quiet['candidate']['acceleration_mm_s2']['rmse']/quiet['baseline']['acceleration_mm_s2']['rmse']
    summary=dict(date='2026-11-04',default_config_changed=False,candidate_status='not_promoted: worse held-out coverage and response',
        native_validation=verification,design=study['design'],train_selected_q=q,train_scores=study['train_scores'],
        selected_and_baseline=[r for r in study['results'] if r['jerk_density'] in [q,.05]],common_frame_comparison=pairs,
        response_results_sha256=sha(response/'results.json'),native_validation_sha256=sha(native/'validation.json'))
    (out/'SUMMARY.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    shutil.copy2(response/'response-study.png',out/'response-study.png')
    rows=[]
    for case in study['design']['cases']:
        name=case['name'];b=baseline[name];c=selected[name];paired=by_pair[name]
        old_phase=paired['baseline']['acceleration_phase'];new_phase=paired['candidate']['acceleration_phase']
        lag='—' if old_phase is None else f"{old_phase['lag_ms']:.1f} / {new_phase['lag_ms']:.1f}"
        rows.append(f"| {name} | {100*b['update_rate']:.1f}% / {100*c['update_rate']:.1f}% | {paired['common_derivative_frames']}/{paired['frames']} | {paired['baseline']['acceleration_mm_s2']['rmse']:.2f} / {paired['candidate']['acceleration_mm_s2']['rmse']:.2f} | {lag} |")
    report=f'''# Z索引回零接入与滤波噪声/响应验证

日期：2026-11-04。已实现Z参考事件输入与等待回零时的像素跟踪；保留当前默认滤波参数。以下均为软件/合成测试，不是实际E6B2、相机或Jetson精度验收。

## Z线的作用与安装条件

用户补充E6B2具有Z线，已记入硬件档案。Z是每转一次的参考信号，见[欧姆龙术语说明](https://www.ia.omron.com/support/guide/34/explanation_of_terms.html)。它给出轴的固定参考方位，**不自动等于滑槽水平，也不在静止上电时直接给绝对倾角**。

本项目A/B两相、1000P/R、转轴1:1直连；四倍频名义0.09°/计数。由于滑槽只需有限角度摆动，应在机械安装时把索引对应的姿态放入允许行程，在已知倾角下标定索引参考角θZ。它可以是水平，也可以是其他已测角度；不需要驱动滑槽整圈转。若索引落在行程外，应调整编码器安装相位或使用其他参考方案，不能默认一定能找得到。

回零流程为：按机械许可范围寻参 → 以固定方向通过指定参考边沿 → FPGA同时锁存连续A/B计数与统一时钟 → 软件建立θZ对应的计数参考 → 后续由A/B更新倾角。此处仅实现参考事件的接收/验证，**没有发送电机指令、自动寻参或实现FPGA RTL**。

原始Z脉冲有宽度。建议采集端规范为逻辑Z窗口有效时的指定A相边沿；[厂家FAQ](https://www.ia.omron.com/support/faq/answer/34/faq00946/)说明可结合A/Z并按A边沿取参考。实际边沿、输出逻辑归一化和锁存次序须随完整型号/接线确定，同方向、同一参考条件复现。完整型号后缀及电气输出仍未确认。

## 原生接口和状态约定

新增显式参数`--encoder-index`，配合`encoder.reference_mode="z_index"`使用。原有默认模式`configured_zero`保持兼容；Z模式未收到合格事件前，不使用配置内的占位`zero_count`代替真实参考。

```csv
timestamp_ticks,count,direction,valid
18000000000000009000,9007199254740993,1,1
```

这是经采集端资格检查的参考事件流，时间戳uint64、连续A/B计数int64，必须与帧/编码器快照同一FPGA时钟和启动会话。`direction`为原始计数方向±1，`valid`为采集端事件有效标记。它不是PC对原始Z电平做脉宽测量或去抖。FPGA应约定A/B更新和参考锁存的确定次序，并保持A/B计数连续，**在Z上锁存参考，不反复清零计数器**。

首次方向匹配且有效的事件锁存cZ，随后θ=θZ+sign×(count−cZ)×2π/4000。`zero_angle_rad`在Z模式中表示已标定θZ，`zero_count`被忽略。配置还包括`index_count_direction`和`index_tolerance_counts`。当前Z模式限定1:1、总行程小于一整圈且θZ在允许角度内；例子见[bearing-track-pitch45-zindex-synthetic.json](bearing-track-pitch45-zindex-synthetic.json)。示例θZ=−45°仅用于合成回放。

事件只在不晚于本帧参考时刻时生效。方向不匹配或`valid=0`的事件不建立参考；只有表头、没有事件的文件保持`waiting_for_index`。编码器快照的`homed`/`direction_valid`许可和过期门槛仍需通过，收到Z不会覆盖采集端故障。

同一会话要求A/B计数持续可信且不重置。若采集端发生计数复位、疑似丢计或回零关系失效，应结束当前会话并重新建立参考，不能只把`homed`从0改回1就认为原参考仍可靠。当前没有热切换参考/启动epoch协议；离线事件文件也可包含首帧之前、同一启动会话的有效参考事件，供启动交接使用。

后续同方向参考事件只校验计数一致性，容差示例为2计数；不会偷偷改原点。偏差超过容差时锁存`index_mismatch`并停止米制观测，当前需重新建立采集/回零会话解除。该检查不能证明所有脉冲都未丢失，且实际容差还需测量重复性。反方向经过有限宽Z窗口可能对应不同参考条件，本版不把它当同一个零位自动重置。

`rail_state.csv`新增`angle_reference`、`index_reference_valid`和`reference_count`。`glints.csv`新增`image_accepted`，与已有`accepted`（米制位置观测）分开：**等待回零、倾角过期或参考故障时，可继续维护符合对称布局的像素轨迹，但不因此输出有效米制观测**。原米制状态仅按既有限时预测规则保持，随后lost。

## 启动缺陷修复与验证

延迟到第3帧才收到Z的回放暴露了原先的耦合：倾角无效导致像素跟踪也停止，运动目标移出初始窗口后，即使完成回零仍无法定位。本次改为独立维护符合光学对称条件的亮斑对及像素搜索速度；未回零时米制坐标仍为空。

9项CTest通过。Z专用测试覆盖超过2^53的参考计数、因果取样、错误接近方向、无效/缺失事件、重复事件不改变原点、偏差故障锁存及严格输入校验。既有运动学/几何/时间戳测试保持通过。

5次原生合成视频回放：正常轨道、编码器故障、旧自由XYZ兼容、延迟Z、Z偏差故障。正常120/120帧更新；延迟Z的前3帧只维护像素轨迹、不输出米制位置，之后**117/117帧接受**；注入第70帧Z偏差后停止位置观测，最终lost。编码器故障版本58个应无效帧均未作为新观测。完整事件均为注入的软件测试元数据，不是物理寻参或原始A/B/Z波形验证。

原始命令、CSV和验证结果位于本机[native目录]({native.as_posix()}/)。

## 加速度噪声与响应：为什么没有直接换低噪参数

新增`rail_filter_replay`直接使用生产代码中的`rail::Filter`，对同一测量序列回放7种jerk过程噪声密度q：1e−6、1e−5、1e−4、1e−3、0.01、0.05、0.2。默认q=0.05保持不变。

测量级仿真包含动态倾角、1kHz理想编码器快照、四倍频0.09°量化、两高光各0.1px独立高斯噪声的中点、30FPS采样，以及不规则采样/丢帧。它没有图像检测、反射/遮挡、真实相位不均匀、曝光/读出、回零误差或物理小球受力。θ=.35sin(.7t+.2)rad；光学和安装几何仍为精确预设。

固定训练组为静止、恒加速度和0.20Hz正弦；0.35Hz正弦、扫频、最小jerk往复、不规则采样为留出组。额外5ms未补偿时差为压力组，不当作正常同步工况。选参只看训练组，使用事先写入`design.json`的研究评分；评分尺度不是用户确认的控制指标。候选q={q:g}在留出组失败后没有调换参数或重新命名留出数据，也没有推广为默认。

| 序列 | 更新率：默认/候选 | 共同导数帧/总帧 | 共同帧加速度RMSE：默认/候选，mm/s² | 共同帧相位滞后：默认/候选，ms |
|---|---:|---:|---:|---:|
{chr(10).join(rows)}

静止组相同{quiet['common_derivative_frames']}帧上，低噪候选将加速度RMSE从{quiet['baseline']['acceleration_mm_s2']['rmse']:.2f}降到{quiet['candidate']['acceleration_mm_s2']['rmse']:.2f}mm/s²，降低{100*reduction:.1f}%。但留出0.35Hz运动中，候选更新率仅{100*selected['holdout_sine035']['update_rate']:.2f}%，共同帧相位滞后约{sine['candidate']['acceleration_phase']['lag_ms']:.1f}ms；默认保持100%更新，共同帧滞后约{sine['baseline']['acceleration_phase']['lag_ms']:.1f}ms。扫频和快速往复上，低噪候选还出现更多创新拒绝和状态重启。

原因是把过程噪声压得过低，相当于更相信“加速度几乎不变”；真实jerk出现时，状态追不上，创新门槛又可能把真实运动判作异常。这是模型与门控的相互作用，不能只通过进一步平滑来修复。

![噪声和响应对比](response-study.png)

相位滞后由已知正弦在t≥2s的输出与真值分别拟合sin/cos得到，仅在该频率/幅度/工况下有意义。表中双方用共同导数帧，更新率分母仍为全部帧；重启预热/缺失导数不填0。它不是独立测得的相机延迟，也不能把一个相位数字机械地用于所有动态信号。静态训练组的改善不能外推成总体精度提升。

当前固定45°视频的原生算法平均处理约{verification['native_process_ms_after_first10']['mean']:.3f}ms，不含采集/解码/CSV写出；约43ms的加速度响应滞后是另一个层面。控制设计需要同时考虑测量时刻、传输等待、滤波响应和执行时刻，不能仅看GPU核心耗时就判断低延迟达标。

## 本轮决定与接下来需要验证的改进

Z参考接入和像素/米制状态分离保留；q=0.05默认不变。q={q:g}只作为被留出工况否决的研究候选存档。[SUMMARY.json](SUMMARY.json)保存两组结果及共同帧指标，全部7种q和输入真值在本机[response目录]({response.as_posix()}/)，原始哈希可核对。

后续更值得做的是：明确控制允许的导数带宽/响应延迟；评估双模型或自适应jerk，区分机动与错误亮斑观测；按当前时刻外推导数时验证过冲和不确定度；完善动态倾角的视频/实机测试。新的模型若参考了这批失败工况，就必须另设新的留出数据，不能再称本批数据为未见验证。Z边沿到真实θZ的重复性、与曝光的同步和真实编码器相位间隔也需要实测。

复现脚本：`tools/study_rail_response.py`生成并回放测量级研究，`tools/validate_native_rail.py`回放原生/Z故障，`tools/write_z_index_response_report.py`只从既有结果生成报告。没有执行电机回零、未接入RL，亦未改变稳定基础标签或推送远程分支。
'''
    (out/'REPORT.md').write_text(report,encoding='utf-8')
    config_name='bearing-track-pitch45-zindex-synthetic.json';shutil.copy2(root/'configs'/config_name,out/config_name)
    checks=dict(status='PASS',native_status=verification['status'],native_frames=120,filter_replays=len(study['results']),cases=len(pairs),
        input_hash_groups=len(pairs),default_config_changed=False,common_frames_checked=True,
        artifact_sha256={name:sha(out/name) for name in ['REPORT.md','SUMMARY.json','response-study.png',config_name]})
    (out/'verification.json').write_text(json.dumps(checks,indent=2))
    if a.archive_docs:
        docs=a.archive_docs.resolve();assets=docs/'data/z-index-response-20261104';assets.mkdir(parents=True,exist_ok=True)
        for name in ['SUMMARY.json','verification.json']:shutil.copy2(out/name,assets/name)
        shutil.copy2(native/'validation.json',assets/'native-validation.json');shutil.copy2(response/'results.json',assets/'response-results.json')
        shutil.copy2(out/'response-study.png',docs/'z-index-response.png')
        archived=report.replace('](response-study.png)','](z-index-response.png)').replace('](SUMMARY.json)','](data/z-index-response-20261104/SUMMARY.json)').replace(f']({config_name})',f'](../configs/{config_name})')
        (docs/'Z_INDEX_AND_RESPONSE.md').write_text(archived,encoding='utf-8')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
