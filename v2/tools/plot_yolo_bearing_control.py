"""Static research plots; normalized-ray correction remains unqualified."""
import argparse
import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from fit_yolo_bearing_bias import predict_bias


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['pack','control','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    pack=read(a.pack/'samples.json');controls=read(a.pack/'yolo-outer-controls.json')['records'];model=read(a.control/'model.frozen-before-evaluation.json');evaluation=read(a.control/'evaluation.json')
    font_path='C:/Windows/Fonts/msyh.ttc';font_manager.fontManager.addfont(font_path);plt.rcParams['font.family']=font_manager.FontProperties(fname=font_path).get_name();plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(14,5.5),layout='constrained')
    for setting,role,label,color,marker in [('band320','calibration_review','宽场景建表：视频2/3','#2875bc','o'),('band320','evaluation_review','宽场景检查：视频4/5','#d77b23','^'),('full320',None,'全图框：本模型不适用','#858585','x')]:
        rows=[r for r in controls if r['yolo'] and r['yolo']['setting']==setting and (role is None or r['role']==role)]
        axes[0].scatter([math.degrees(r['yolo_features']['alpha_x_rad']) for r in rows],[math.degrees(r['yolo_to_outer']['delta_alpha_x_rad']) for r in rows],label=label,c=color,marker=marker,s=43)
    lo,hi=model['normalized_xy_bounds'][0];xx=np.linspace(lo,hi,150);yy=np.mean([r['yolo_features']['normalized_xy'][1] for r in controls if r['id'] in model['calibration_ids']])
    delta=[math.degrees(math.atan2(predict_bias(model,[x,yy])[0],1)-math.atan2(x,1)) for x in xx]
    axes[0].plot(np.degrees(np.arctan(xx)),delta,color='#219576',label='冻结的低阶补偿曲线（研究）');axes[0].axhline(0,color='#cccccc',lw=1)
    axes[0].set(xlabel='YOLO候选有符号视线角 αx / °',ylabel='人工外缘角 − YOLO角 / °',title='离轴位置与偏差：不同检测视图分开');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
    x=np.arange(len(evaluation));raw=axes[1].bar(x-.18,[r['raw']['pixel_center_delta_px'] for r in evaluation],width=.36,label='原YOLO',color='#9da8b4');trial=axes[1].bar(x+.18,[r['trial']['pixel_center_delta_px'] for r in evaluation],width=.36,label='补偿试验',color='#39a498')
    for i,r in enumerate(evaluation):
        if not r['within_empirical_domain']:
            for bars in [raw,trial]:bars[i].set_hatch('//');bars[i].set_alpha(.45)
    axes[1].set(xticks=x,xticklabels=[r['id'].replace('E-','') for r in evaluation],ylabel='相对人工外缘的二维中心差 / px',title='检查组逐点比较；斜纹为范围外，不应应用');axes[1].tick_params(axis='x',rotation=65,labelsize=8);axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('YOLO偏差控制试验：未采用；候选K/D，光心距离未知',fontsize=14)
    fig.savefig(a.output/'yolo-bias-control.png',dpi=170);plt.close(fig)
    cards=[];font=ImageFont.truetype(font_path,14)
    for s in pack['samples']:
        im=Image.open(a.pack/s['assets']['raw']).convert('RGB');card=Image.new('RGB',(240,292),(19,27,35));card.paste(im,(0,52));draw=ImageDraw.Draw(card)
        draw.text((5,3),s['id']+(' 建表' if s['role']=='calibration_review' else ' 检查'),font=font,fill=(235,235,235))
        f=s.get('yolo_features');label=f'YOLO αx={math.degrees(f["alpha_x_rad"]):.2f}°' if f else '无唯一YOLO框'
        draw.text((5,27),label,font=font,fill=(245,195,100));cards.append(card)
    sheet=Image.new('RGB',(960,1168),(19,27,35))
    for i,c in enumerate(cards):sheet.paste(c,((i%4)*240,(i//4)*292))
    sheet.save(a.output/'paired-review-contact.jpg',quality=94)
    print(json.dumps(dict(plots=['yolo-bias-control.png','paired-review-contact.jpg'],physical_angles_qualified=False)),flush=True)


if __name__=='__main__':main()
