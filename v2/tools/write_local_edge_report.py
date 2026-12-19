"""Report complete local-edge audit, including failures that prevent promotion."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);args=p.parse_args();out=args.study.resolve()
    data=json.loads((out/'audit/results.json').read_text());rows=data['cases']
    assert json.loads((out/'audit/checks.json').read_text())['execution']=='PASS'
    def score(row):return f'{row["metrics"]["full_accurate_rate_2mm"]:.1%}'
    def error(row):
        value=row['metrics'].get('posterior_position_m');return f'{value["p95"]*1000:.3f}' if value else '无观测'
    negative=[r for r in rows if r['group']=='no_target']
    totals={mode:dict(frames=sum(r['metrics']['frames'] for r in negative if r['mode']==mode),
        false_observations=sum(r['metrics']['no_target_false_observations'] for r in negative if r['mode']==mode),
        valid_states=sum(r['metrics']['no_target_valid_states'] for r in negative if r['mode']==mode)) for mode in ['legacy','local']}
    steel={r['mode']:r for r in rows if r['group']=='blender'}
    lines=['# 金属球轮廓：控制实验与候选策略审核','',
        '本轮日期：2026-11-01。已完成3组128 samples单帧Blender控制素材、6次控制回放、原48帧金属片段对照、线性图像链路对照，以及38组候选策略审核。全部仍为合成数据；材质、几何和成像链未按实物标定。',
        '', '**结论：保留legacy默认策略，local候选未通过推广条件。** 新候选提高了部分金属帧的观测接受率，但未达到位置精度门槛，还引入了无目标噪声误接受和更差的初始化容差。',
        '', '## 单帧控制：材质与阴影','',
        '从同一场景取第1帧，将samples由32提高为128，再分别替换球为漫反射材质、关闭球对shadow ray的可见性。后者是非物理诊断控制，不是可以在真实系统中使用的照明方案；不代表所有间接阴影均被移除。每个变体仅一帧，不能当成统计精度验收。','',
        '| 控制素材 | 策略 | 接受观测 | 单帧球心误差 (mm) |','|---|---|---:|---:|']
    controls=json.loads((out/'control-comparison.json').read_text())
    for c in controls:
        e='无观测' if c['points_position_error_m'] is None else f'{c["points_position_error_m"]*1000:.3f}'
        lines.append(f'| {c["case"]} | {c["mode"]} | {c["accepted"]} | {e} |')
    lines+=['','提高采样数后，金属球的首帧大偏差仍存在；漫反射对照明显更好。关闭球的投影阴影也未消除金属球偏差。这支持继续检查反光材质下的边缘定义与关联；尚未完成samples/seed的严格收敛检查，不能宣称渲染噪声已被排除。','',
        '## 候选做了什么','',
        '- legacy沿用初始化得到的统一亮暗极性、较强梯度/对比度门槛和偏向外侧的候选选择。',
        '- local允许每条射线使用两种亮暗方向，检查实际梯度峰、法向一致性和局部对比度；在预测半径附近的窄范围优先选最近峰。',
        '- local目前梯度下限1.8、灰度差下限4，搜索半宽min(band,max(3px,0.06r))；这些是实验参数，没有按真实相机噪声标定。',
        '- 后端最小弧覆盖200°、残差和内点门槛保持原值，没有把缺少图像证据的预测点补成轮廓。窄范围选择本身仍对测量施加条件，不能把拟合输出当成无偏独立观测。',
        '', '## 位置准确率与接受率','',
        '| 数据 | 策略 | 完整观测接受率 | 完整准确观测率≤2mm | 接受观测误差P95 (mm) |','|---|---|---:|---:|---:|']
    for row in rows:
        if row['group'] not in ['heldout','blender']:continue
        r=row['metrics'];lines.append(f'| {row["id"]} | {row["mode"]} | {r["full_observation_rate"]:.1%} | {score(row)} | {error(row)} |')
    lines+=['',f'金属片段local为{steel["local"]["metrics"]["full_accepted"]}/{steel["local"]["metrics"]["full_frames"]}帧接受观测，准确观测率≤2mm为{score(steel["local"])}，条件位置P95为{error(steel["local"])}mm。旧策略接受{steel["legacy"]["metrics"]["full_accepted"]}帧、条件P95为{error(steel["legacy"])}mm；不能把两者的条件P95当成同覆盖率的公平精度比较，单样本也不能代表误差分布。新策略输出更多状态不等于已达到可用精度。',
        '相似球替代场景中，两种策略均把目标遮挡期间的30帧接受为新观测；候选策略没有解决目标身份问题。',
        '', '## 无目标噪声负样本','',
        '画面中没有球，只有灰度背景及量化前的加性噪声；显式给出一个虚构初始ROI/半径，检查错误初始化或旧先验能否在噪声中维持虚假观测。这是条件负样本，不代表完整自动检测系统的现场误报率。噪声不是OV2640实测模型。','',
        '| 策略 | 总帧数 | 无球时误接受观测 | 无球时state_valid帧数 |','|---|---:|---:|---:|']
    for mode,t in totals.items():lines.append(f'| {mode} | {t["frames"]} | {t["false_observations"]} | {t["valid_states"]} |')
    lines+=['','local的较低阈值与预测半径邻域约束，会让部分随机边缘形成看似合理的圆弧；这是机制解释，具体误差贡献还需候选级消融。当前条件协方差和state_valid没有完整覆盖这种选择偏差，不能把该标志当成外部精度保证。','',
        '## 初始化容差','',
        '| 输入与扰动 | 策略 | 完整准确观测率≤2mm |','|---|---|---:|']
    for r in rows:
        if r['group']=='initialization':lines.append(f'| {r["id"]} | {r["mode"]} | {score(r)} |')
    lines+=['','清晰素材中，旧策略对半径±10%、中心偏6px仍保持准确观测；local大多无法恢复。这是窄邻域候选对初值依赖过强的直接证据。首帧真实位置/尺寸提示已用于正常对照，实际自动初始化尚未验收。','',
        '## 光度域对照','',
        '保留PNG预览输入，同时从32位线性EXR解码RGB、施加固定增益4、裁剪后RGB565量化，复用同一跟踪链路。该增益是测试参数，不是实测相机增益。FFmpeg解码的浮点RGB与Blender直接读EXR的3个像素进行了逐通道核对，避免平面GBR顺序和上下翻转错误。',
        '本轮线性域local回放的接受率约66.7%、准确观测率≤2mm仍为0、条件位置P95约6.0mm。单纯改变光度域未解决问题；此对照不能证明真实ISP或伽马响应已被标定。','',
        '## 下一步改进与基础','',
        '| 改进方向 | 为什么需要 | 所需基础与验收 |','|---|---|---|',
        '| 噪声感知候选与误接受抑制 | local在纯噪声中产生虚假观测 | 测量处理域的噪声、梯度噪声与相关性；保留无球、遮挡及低对比度负样本，先通过误接受门槛再谈覆盖率 |',
        '| 多候选几何关联 | 最外侧和最近峰都可能不是球轮廓 | 每条射线保留多个候选，用全局轮廓一致性及观测可辨识度选取；测试坏初值和尺度突变，不能只在已知半径邻域取点 |',
        '| 光度/PSF与轮廓位置模型 | 梯度峰位置可能偏离几何遮挡边界 | 线性图像、响应曲线、像素积分/抗锯齿、PSF及材质/照明对照；检查径向系统偏差，不只看拟合残差 |',
        '| 真实几何分割与语义归因 | 当前只能知道点相对理论轮廓的位置 | 增加物体ID、深度/法向及更完整遮挡真值，区分内部反光、槽壁和阴影；几何可见不等于光度可见 |',
        '| 成像与机械约束的分工 | 金属球的表观半径可能含系统偏差 | 若未来有同步实测滑槽倾角，可另测机械几何融合对深度估计的帮助；当前不默认存在或精确已知该输入 |',
        '| 渲染与实物对应 | 当前只有占位材质与32 samples片段 | 独立材质、灯光、轨迹与samples/seed收敛测试，随后用实际球/槽/相机标定数据验收，避免过拟合单片段 |','',
        '## 代码与复现','',
        '默认仍为`--edge-mode legacy`；`--edge-mode local`仅保留作可复现的实验候选，不建议作为可靠测量基础。`--edge-polarity dark/bright`与local不可组合，local使用每条边缘的局部方向。',
        '```powershell',
        'python v2/tools/benchmark_local_edges.py --stage-fixtures PATH_TO_STAGE_FIXTURES --blender-fixture PATH_TO_STEEL_FIXTURE --output STUDY_ROOT/audit',
        'python v2/tools/benchmark_blender_controls.py --fixtures PATH_TO_THREE_CONTROL_DIRS --output STUDY_ROOT',
        'python v2/tools/blender_replay.py --fixture PATH_TO_STEEL_FIXTURE --output STUDY_ROOT/steel-clip --edge-mode local',
        'python v2/tools/blender_replay.py --fixture PATH_TO_STEEL_FIXTURE --output STUDY_ROOT/steel-linear4 --edge-mode local --image-domain linear --linear-gain 4',
        'python v2/tools/write_local_edge_report.py --study STUDY_ROOT',
        '```','',
        '本轮5项CTest及原配置/时间戳检查通过，默认legacy在7个旧场景的精度指标与之前完全相同；48帧默认行为的非计时输出也相同。38组审核的执行成功与候选能力未通过分开记录。GPU共享负载下的耗时不作为本轮性能验收。','',
        '[38组逐项结果](audit/results.json) · [静帧控制对照](control-comparison.json) · [核查记录](verification.json) · [原场景与失败报告](../blender-tracking/REPORT.md)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(out/'REPORT.md')


if __name__=='__main__':main()
