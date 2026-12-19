"""Summarize the sparse lighting probes and bounded-consensus audit without promotion."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from evaluate_sphere_stages import projection


def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);args=p.parse_args()
    root=args.study.resolve();matrix=root/'matrix'
    probes=json.loads((root/'matrix-evaluation/results.json').read_text())['cases']
    audit=json.loads((root/'final-audit/results.json').read_text())
    assert len(probes)==27 and len(audit['cases'])==38
    assert {r['runs']['consensus']['executable_sha256'] for r in probes}=={audit['exe_sha256']}
    cases={r['id']:r['metrics'] for r in audit['cases']}
    layouts=['soft_front','small_front','soft_side'];colors=['dark','mid','light']
    fig,axes=plt.subplots(3,3,figsize=(10,9));fig.suptitle('Steel sphere lighting probes - cyan: independent true silhouette')
    for i,layout in enumerate(layouts):
        for j,color in enumerate(colors):
            source=matrix/(color+'-'+layout)/'pose-000'
            image=plt.imread(source/'frames/000000.png');profile=json.loads((source/'profile.json').read_text())
            truth=json.loads((source/'truth.json').read_text())[0];a=profile['assumed_intrinsics']
            k=np.array([[a['fx_px'],0,a['cx_px']],[0,a['fy_px'],a['cy_px']],[0,0,1.]])
            c=np.array([truth[f'camera_{axis}_m'] for axis in 'xyz']);r=profile['ball_diameter_m']/2
            _,h,_=projection(c,k,r);inv=np.linalg.inv(k)
            q=inv.T@(np.eye(3)*(c@c-r*r)-np.outer(c,c))@inv;aa=q[:2,:2];b=q[:2,2]
            directions=np.column_stack([np.cos(np.linspace(0,2*np.pi,361)),np.sin(np.linspace(0,2*np.pi,361))])
            distance=np.sqrt((b@np.linalg.solve(aa,b)-q[2,2])/np.einsum('ni,ij,nj->n',directions,aa,directions))
            curve=h+directions*distance[:,None];ax=axes[i,j];ax.imshow(image);ax.plot(*curve.T,color='cyan',lw=.65,alpha=.75)
            ax.set_xlim(h[0]-90,h[0]+90);ax.set_ylim(h[1]+80,h[1]-80);ax.set_title(color+' / '+layout,fontsize=10);ax.axis('off')
    fig.tight_layout();fig.savefig(root/'lighting-probes.png',dpi=150);plt.close(fig)

    text=['# 槽色、照明、偏振与多候选轮廓审核','',
        '日期：2026-11-01。结论：槽色与照明会改变真实轮廓的可见性；当前多候选策略未通过金属球精度条件，保留 legacy 默认。偏振镜值得实测，但本轮没有偏振渲染或真实滤镜数据。','',
        '## 本轮完成范围','',
        '- 3种中性槽面线性基色（0.02/0.11/0.65）×3种同侧布光×3个球位置，共27张128 samples/像素的 OptiX 图像；81次单帧回放。',
        '- 布光为原大面积前侧灯、小面积前侧灯（边长20mm）、大面积侧灯；灯功率保持相同，但没有等照度标定。槽底与槽壁共享材质。',
        '- 38组时序/负例/初始化对照；新增 CUDA 三切线已知半径球心几何验证，连同原有测试共6项通过。',
        '- 单帧使用真值初始种子，只检验该位置的图像证据和观测更新，不能解释为自主发现率或连续跟踪率。所有材料、几何和 CMOS 响应仍为占位参数；128 samples 未做严格渲染收敛验收。',
        '- 输入为 Standard/sRGB 预览经 RGB565 量化后的无损 FFV1，非标定传感器原始数据。EXR 保留但本矩阵未用线性域重跑；本轮不评价延迟。','',
        '![首个位置的9种配置，青线为独立真值轮廓](lighting-probes.png)','',
        '## 槽色与布光的证据','',
        '沿精确球体投影轮廓取128个方向，在内外各1.2px处采样灰度差绝对值。下表为3位置的平均轮廓对比度覆盖；4/14是诊断阈值，未按真实相机噪声标定，也不等于可用边缘比例。最后一列列出实验 local 在接受观测时的逐位置三维球心误差，拒绝记为“拒”。','',
        '| 槽面/布光 | 灰度差>4覆盖 | 灰度差>14覆盖 | consensus候选池中贴近真值的射线数（≤0.75px，满分128） | local误差mm（3位置） |',
        '|---|---:|---:|---|---|']
    for color in colors:
        for layout in layouts:
            rows=[r for r in probes if r['case']==color+'-'+layout]
            low=np.mean([r['photometry']['fraction_abs_gt4'] for r in rows]);high=np.mean([r['photometry']['fraction_abs_gt14'] for r in rows])
            available='/'.join(str(r['runs']['consensus']['true_contour_candidate_rays_075px']) for r in rows)
            errors='/'.join(f"{r['runs']['local']['position_error_mm']:.2f}" if r['runs']['local']['accepted'] else '拒' for r in rows)
            text.append(f'| {color}/{layout} | {low:.1%} | {high:.1%} | {available} | {errors} |')
    text+=['','本组合中，浅色槽面通常比深色提供更多有对比度的真轮廓；小面积前侧灯在多个位置优于当前大面积前侧灯。浅色侧光虽然有较高亮度差，候选定位却未必更好。不能据此断言白色或小光源普遍最优：照明角度、钢球反射的环境和阴影都参与结果，真实表面粗糙度尚未知。',
        '', '候选池中只有17–96条射线贴近真值，而错误模型可获得80–108条“支持”。这说明模型支持数大不代表找到球体外轮廓；反光、阴影也可形成自洽的错误曲线。提高亮度差还不足以证明边缘位置无偏。','',
        '## 有界候选搜索做了什么','',
        '通过 `--edge-mode consensus` 显式启用：128条射线，每条最多8个双极性梯度峰，最多1024候选；4096个三切线已知半径球面假设（有界随机采样，不是所有组合穷举），GPU逐射线验证，每条射线最多贡献一次。',
        '投影采用已知球半径与相机内参的切锥模型，而非将离轴球简单假定成正圆。法向、像素残差、角度间隔、位置/尺度门控、支持数和竞争模型共同筛选；竞争模型接近则拒绝。运动先验可参与提案，但必须有图像支持，选中的原始边缘只在既有后端更新一次。',
        '当前门槛至少80条射线，竞争模型支持差至少7条、像素容差0.75px；density_ratio只是基于均匀半径假设的启发式比值，未校准为置信概率。80射线要求也使其不适合仅剩小圆弧的重遮挡。模型摘要约150KB/帧需传回CPU排序，因此不能声称仅回传128个点或完成Jetson性能验收。','',
        '## 时序审核结果','',
        '| 素材 | legacy位置P95(mm) | consensus位置P95(mm) | 说明 |',
        '|---|---:|---:|---|']
    for name,label in [('clean_rgb565_ffv1','清晰圆'),('low_contrast','低对比'),('noise8','噪声8'),('rails','槽线'),('occlusion','遮挡素材'),('fast_sharp','快速清晰'),('steel','Blender钢球48帧')]:
        a=cases[name+'-legacy'];b=cases[name+'-consensus']
        pa=a['posterior_position_m']['p95']*1000;pb=b['posterior_position_m']['p95']*1000
        note='仅全可见且接受观测帧的条件误差'
        if name=='steel':note=f"接受{a['full_accepted']}/{a['full_frames']}→{b['full_accepted']}/{b['full_frames']}；两者≤2mm准确帧均0"
        text.append(f'| {label} | {pa:.3f} | {pb:.3f} | {note} |')
    text+=['','- 纯色及两档噪声、两种噪声种子共300帧无目标负例：两个策略均0次假观测。这不是对真实复杂背景误检率的上界。',
        '- 相似球替换负例：两者在目标隐藏的30帧均错误接受30帧；纯几何无法解决相同外观目标的身份问题。',
        '- 清晰圆初始化半径±10%、中心偏6px时两者均120/120帧达到≤2mm；金属片段这3组初始化变体两者均0帧达到≤2mm。',
        '- 遮挡素材的10帧部分可见与10帧全遮挡均未接受观测；本轮不支持小圆弧追踪能力的推广结论。',
        '- 所有审核是合成数据回归；6项测试通过代表几何/时间链等实现检查通过，不能替代金属球算法验收。','',
        '**决定：不推广 consensus，也不推广上一轮 local。默认 legacy 未改。** 新模式保留可重现实验与候选诊断日志。下一步应改善成像证据与轮廓偏差建模，单纯扩大候选数量不足以解决错误轮廓。','',
        '## 偏振镜如何加入实测','',
        '用户现有摄影偏振镜可先做镜头前的单片检偏测试。若为CPL，按摄影镜片正常方向安装，旋转前环找有效角度；不能保证钢球所有位置的反射都能同时消除。反射偏振随材料与局部入射面变化，球面不同位置的情况不同。',
        '更可控的第二组为灯前线偏振片＋镜头前检偏镜，比较平行、近交叉以及若干中间角度。镜头CPL的实际消光性能需实测，不宜根据“专业”标称替代整条光路验证。多灯时需分别考虑偏振方向，并控制环境光。',
        '两阶段A/B：先锁定曝光、增益、白平衡/伽马、球位置和灯功率，比较不加镜、单镜0/30/60/90/120/150°以及交叉布置，记录亮度、饱和像素、边缘对比度、静止球心抖动和重复定位偏差；再在保持同一短曝光与增益的前提下增加灯亮度匹配有效信号，比较移动球跟踪率、误接受、速度/预测误差。',
        '偏振有光损耗，理想单片对非偏振光也只透过一半，实际器件与交叉光路需测量。不应靠自动拉长曝光抵消，否则可能增加运动模糊。对钢球要以真实外轮廓定位效果评估，不能只看高光面积缩小。',
        '当前 Blender Cycles 场景没有偏振输运。本报告未通过降低高光或修改金属度伪造偏振效果。若将来需要物理偏振仿真，可另评估支持 Stokes/Mueller 偏振输运的 Mitsuba；本轮未安装、未实现。','',
        '## 改进优先级与所需基础','',
        '1. 优先做固定曝光下的槽面/灯位/偏振A/B。基础：真实球、候选槽面、可调恒流灯、现有偏振镜、相机能锁定曝光与增益。至少覆盖整个轨迹和多个滑槽俯仰角。',
        '2. 用独立测量的静止球位置/半径检验轮廓偏差，划分真外轮廓、阴影、内部反光；优化候选后再用未参与调参的位置和照明验证。基础：标定内参/畸变、球径、可重复定位及真实数据。',
        '3. 将噪声/饱和/局部对比度用于边缘不确定度与拒绝规则，并为部分圆弧提供条件数/可观测性约束。不能把先验补出的点当测量。基础：暗场、平场、多曝光和多增益数据；保留无目标及相似球负例。',
        '4. 根据曝光中心/行时序评价运动模糊与滚动快门，再测速度、加速度和预测。基础：可信曝光时间映射、行周期、硬件帧时间戳；FPGA帧周期不能直接代替曝光长度。',
        '5. 在 Orin Nano Super 上做无诊断日志与带日志的隔离延迟测试。基础：实际软件环境与相机数据接入；PC GPU共享负载结果不能替代部署性能。','',
        '## 复现与来源','',
        '`blender_light_matrix.py` 生成矩阵；`benchmark_light_matrix.py` 回放与真轮廓诊断；`benchmark_local_edges.py --modes legacy consensus` 完成38组审核；`write_lighting_report.py` 汇总。矩阵由原 steel-clip 的 scene.blend 和真值生成，参数/灯位见各case/settings.json。',
        '主机评估依赖 numpy、imageio-ffmpeg，报告绘图另需 matplotlib；Blender 脚本使用其内置 Python。先按 BLENDER_TESTING.md 生成48帧基础素材；矩阵脚本固定抽取0/24/47帧，不能传入不足48帧的基础片段。',
        '```powershell',
        "& 'G:/SteamLibrary/steamapps/common/Blender/blender.exe' --background --factory-startup --threads 2 --python-exit-code 1 --python v2/tools/blender_light_matrix.py -- --base v2/results/blender/steel --output v2/results/lighting/matrix --samples 128 --device OPTIX",
        'python v2/tools/benchmark_light_matrix.py --matrix v2/results/lighting/matrix --output v2/results/lighting/matrix-evaluation',
        'python v2/tools/benchmark_local_edges.py --stage-fixtures PATH_TO_STAGE_FIXTURES --blender-fixture v2/results/blender/steel --output v2/results/lighting/final-audit --modes legacy consensus',
        'python v2/tools/write_lighting_report.py --study v2/results/lighting',
        '```',
        '原始结果：`matrix-evaluation/results.json`、`final-audit/results.json`；每次回放保留命令或run_options、输入/可执行文件哈希、CSV与候选日志。',
        f"可执行文件SHA256：`{audit['exe_sha256']}`。",
        '- [Edmund：偏振、交叉偏振抑制高光与光损耗](https://www.edmundoptics.com/knowledge-center/application-notes/optics/introduction-to-polarization/)',
        '- [Mitsuba：偏振输运](https://mitsuba.readthedocs.io/en/stable/src/key_topics/polarization.html)',
        '- [Fischler/Bolles：RANSAC原论文](https://www.sri.com/wp-content/uploads/2021/12/ransac-publication.pdf)','']
    (root/'REPORT.md').write_text('\n'.join(text),encoding='utf-8')
    print(root/'REPORT.md')


if __name__=='__main__':main()
