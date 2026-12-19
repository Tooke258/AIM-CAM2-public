"""Inspect independent outer-edge geometry and unqualified diameter/width ratios."""
import argparse
import json
from pathlib import Path
import av
import cv2
import numpy as np
from trough_width_reference import detect_trough_edges,local_trough_width,cross_track_diameter_ratio


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--video',type=Path,required=True);p.add_argument('--observations',type=Path,required=True)
    p.add_argument('--roi',nargs=4,type=int,required=True);p.add_argument('--frames',nargs='+',type=int);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False);obs=json.loads(a.observations.read_text())['frames'];picks=set(a.frames or np.linspace(0,len(obs)-1,8).round().astype(int).tolist());tiles=[];rows=[]
    for i,f in enumerate(av.open(str(a.video)).decode(video=0)):
        if i not in picks:continue
        im=f.to_ndarray(format='bgr24');frame=detect_trough_edges(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),a.roi);r=obs[i]
        row=dict(frame=i,trough_frame=frame,observed_center=r['center'],ratio_is_not_a_measurement=True)
        if frame['valid']:
            for name in ['top','bottom']:
                lo,hi=frame['x_coverage'];xx=np.linspace(lo,hi,128)
                points=np.column_stack((xx,np.polyval(frame[name]['coefficients'],xx))).round().astype(np.int32)
                cv2.polylines(im,[points],False,(0,255,0),2)
            if r['center']:
                width=local_trough_width(frame,r['center']);row['local_width_px']=width
                if width is not None:
                    diameters=r['support_ellipse']['diameters'] if r['support_ellipse'] else [2*r['support_ring_radius']]*2
                    row['diameter_to_outer_width_ratios']=(np.sort(diameters)/width).tolist()
                    ellipse=r['support_ellipse'] or dict(center=r['center'],diameters=diameters,angle_deg=0.)
                    row['cross_track_diameter_to_width_ratio']=cross_track_diameter_ratio(frame,ellipse)
        x,y,w,h=a.roi;strip=cv2.resize(im[y:y+h,x:x+w],(960,210));tile=np.full((470,960,3),25,np.uint8);tile[:210]=strip
        if r['center']:
            cx,cy=np.clip(np.rint(r['center']).astype(int),[100,100],[im.shape[1]-101,im.shape[0]-101])
            e=r['support_ellipse']
            if e:cv2.ellipse(im,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),(0,220,255),1,cv2.LINE_AA)
            tile[220:460,:240]=cv2.resize(im[cy-100:cy+100,cx-100:cx+100],(240,240))
        cv2.putText(tile,f'frame {i} | outer edges provisional',(255,250),cv2.FONT_HERSHEY_SIMPLEX,.7,(230,230,230),1)
        cv2.putText(tile,f'local width: {row.get("local_width_px",0):.2f} px',(255,290),cv2.FONT_HERSHEY_SIMPLEX,.7,(230,230,230),1)
        ratios=row.get('diameter_to_outer_width_ratios')
        label='no supported width / fine boundary' if ratios is None else f'candidate / width: {ratios[0]:.3f}, {ratios[1]:.3f}'
        cv2.putText(tile,label,(255,330),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,220,255),1)
        cv2.putText(tile,'nominal physical D/W = 10/18; NOT a pixel gate',(255,370),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,220,255),1)
        tiles.append(tile);rows.append(row);print(json.dumps(row),flush=True)
    cv2.imwrite(str(a.output/'contact.jpg'),np.vstack(tiles));(a.output/'observations.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
