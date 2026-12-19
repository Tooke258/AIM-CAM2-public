"""Decode every frame, audit PTS and make non-destructive scene contact sheets."""
import argparse
import json
from pathlib import Path
import av
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True);a=p.parse_args()
    split=json.loads((a.batch/'split.json').read_text());summaries=[]
    for clip in split['clips']:
        root=Path(clip['local_path']).parent;stamps=[];sizes=set();samples=[]
        with av.open(clip['local_path']) as source:
            stream=source.streams.video[0];estimated=stream.frames
            picks=set(np.linspace(0,max(0,estimated-1),6).round().astype(int).tolist())
            for i,f in enumerate(source.decode(video=0)):
                if f.pts is None:raise ValueError('Missing PTS')
                stamps.append(float(f.pts*f.time_base));sizes.add((f.width,f.height))
                if i in picks:
                    im=cv2.resize(f.to_ndarray(format='bgr24'),(640,360))
                    cv2.putText(im,f'clip {clip["clip"]} frame {i}',(8,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2)
                    samples.append(im)
        dt=np.diff(stamps)
        if np.any(dt<=0):raise ValueError('Nonincreasing PTS')
        while len(samples)%2:samples.append(np.zeros((360,640,3),np.uint8))
        cv2.imwrite(str(root/'contact.jpg'),np.vstack([np.hstack(samples[i:i+2]) for i in range(0,len(samples),2)]))
        row=dict(clip=clip['clip'],role=clip['role'],frames=len(stamps),size=list(next(iter(sizes))),
            duration_s=stamps[-1]-stamps[0],dt_median_ms=float(np.median(dt)*1000),dt_p95_ms=float(np.quantile(dt,.95)*1000),
            dt_max_ms=float(dt.max()*1000),sha256=clip['sha256'],exposure_timestamps=False)
        summaries.append(row);print(json.dumps(row),flush=True)
    (a.batch/'media-audit.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__=='__main__':main()
