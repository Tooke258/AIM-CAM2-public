"""Paired manual QC, fixed-model checks and automatic-vs-manual separation."""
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
from paired_boundary_calibration import PairGeometry
from fit_pseudo_outer_mapping import predict_mapping


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['pairs','pack','annotations','mapping-dir','automatic-dir','camera-config','output']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
    pairs=read(a.pairs)['records'];pack=read(a.pack);samples={s['id']:s for s in pack['samples']};labels={r['id']:r for r in read(a.annotations)['samples']}
    model=read(a.mapping_dir/'model.frozen-before-evaluation.json');evals=read(a.mapping_dir/'evaluation.json');automatic={r['id']:r for r in read(a.automatic_dir/'observations.json')};geometry=PairGeometry(read(a.camera_config))
    font_path='C:/Windows/Fonts/msyh.ttc';font_manager.fontManager.addfont(font_path);plt.rcParams['font.family']=font_manager.FontProperties(fname=font_path).get_name();plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(14,5.3),layout='constrained')
    for role,label,color,marker in [('calibration_review','建表8帧：视频2/3','#2875bc','o'),('evaluation_review','检查8帧：视频4/5','#d77b23','^')]:
        rr=[r for r in pairs if r['role']==role and r['pair_available']]
        axes[0].scatter([math.degrees(r['pseudo_features']['alpha_x_rad']) for r in rr],[math.degrees(r['pseudo_to_outer']['delta_alpha_x_rad']) for r in rr],label=label,c=color,marker=marker,s=48)
    xmin,xmax=model['normalized_xy_bounds'][0];xx=np.linspace(xmin,xmax,160);yy=-.07
    axes[0].plot(np.degrees(np.arctan(xx)),[math.degrees(math.atan2(predict_mapping(model,[x,yy])[0],1)-math.atan2(x,1)) for x in xx],color='#20977b',label='只用建表组冻结的映射')
    axes[0].set(xlabel='人工伪圆中心候选αx / °',ylabel='外缘αx − 伪圆αx / °',title='人工配对呈现位置相关偏差');axes[0].grid(alpha=.2);axes[0].legend(fontsize=9)
    x=np.arange(len(evals));axes[1].bar(x-.25,[r['raw_pixel_difference_px'] for r in evals],width=.25,label='直接用人工伪圆中心',color='#9ca8b3');axes[1].bar(x,[r['corrected_pixel_difference_px'] for r in evals],width=.25,label='人工伪圆＋冻结映射',color='#46a596')
    axes[1].bar(x+.25,[automatic[r['id']]['corrected_outer_difference_px'] if automatic[r['id']]['corrected_outer_difference_px'] is not None else np.nan for r in evals],width=.25,label='自动伪圆＋同一映射',color='#9176ba')
    axes[1].set(xticks=x,xticklabels=[r['id'].replace('E-','').replace('P-','') for r in evals],ylabel='相对人工外缘中心的二维差 / px',title='检查8帧；自动分支缺3帧，空白不代表零误差');axes[1].tick_params(axis='x',rotation=55,labelsize=8);axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.2)
    fig.suptitle('伪圆→外缘：单安装条件的小样本结果；不是跨距离或物理精度验收',fontsize=13);fig.savefig(a.output/'paired-mapping-check.png',dpi=170);plt.close(fig)
    font=ImageFont.truetype(font_path,14);tiles=[]
    for r in pairs:
        s=samples[r['id']];image=cv2.imread(str(a.pack.parent/s['assets']['full']));origin=np.asarray(s['crop']['origin']);cx,cy=origin;crop=image[cy:cy+240,cx:cx+240];panels=[]
        obs=r['pseudo_features']['normalized_xy'];mapped=geometry.bearing.camera.project([*predict_mapping(model,obs),1.]);auto=automatic[r['id']]
        manual_delta=float(np.linalg.norm(mapped-r['outer_ellipse']['center']))
        for name in ['原图','人工配对','人工伪圆映射','自动检测＋映射']:
            im=crop.copy()
            def drawellipse(e,color):cv2.ellipse(im,(tuple(np.asarray(e['center'])-origin),tuple(e['diameters']),e['angle_deg']),color,1,cv2.LINE_AA)
            if name!='原图':drawellipse(r['outer_ellipse'],(255,220,80))
            if name in ['人工配对','人工伪圆映射']:drawellipse(r['pseudo_ellipse'],(40,190,255))
            target=mapped if name=='人工伪圆映射' else auto['corrected_center'] if name=='自动检测＋映射' else None
            if name=='自动检测＋映射' and auto['pseudo_ellipse']:drawellipse(auto['pseudo_ellipse'],(40,190,255))
            if target is not None:cv2.drawMarker(im,tuple(np.rint(np.asarray(target)-origin).astype(int)),(90,235,110),cv2.MARKER_CROSS,15,1)
            card=Image.new('RGB',(240,290),(18,26,34));card.paste(Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)),(0,50));draw=ImageDraw.Draw(card);draw.text((4,1),r['id']+' '+name,font=font,fill=(235,235,235))
            text=f'人工中心差 {manual_delta:.3f}px' if name=='人工伪圆映射' else f'人工中心差 {auto["corrected_outer_difference_px"]:.3f}px' if name=='自动检测＋映射' and target is not None else '无自动候选' if name=='自动检测＋映射' else '青：外缘；橙：伪圆' if name=='人工配对' else '源图：不加算法标记'
            draw.text((4,25),text,font=font,fill=(245,195,100));panels.append(card)
        joined=Image.new('RGB',(960,290))
        for j,card in enumerate(panels):joined.paste(card,(j*240,0))
        joined.save(a.output/(r['id']+'.jpg'),quality=94);tiles.append(joined)
    for start in range(0,len(tiles),4):
        sheet=Image.new('RGB',(960,290*len(tiles[start:start+4])))
        for i,tile in enumerate(tiles[start:start+4]):sheet.paste(tile,(0,i*290))
        sheet.save(a.output/f'pair-qc-{start//4+1:02d}.jpg',quality=93)
    print(json.dumps(dict(samples=len(tiles),plots='paired-mapping-check.png',physical_accuracy_qualified=False)),flush=True)


if __name__=='__main__':main()
