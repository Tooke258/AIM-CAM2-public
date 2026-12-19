"""PC/CAM2 numeric portability and conditional component timing on lossless patches."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np

from refine_support_boundary import refine_support_boundary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();cv2.setNumThreads(1)
    records=json.loads(a.manifest.read_text())['patches'];images=[]
    for r in records:
        gray=cv2.imread(str(a.manifest.parent/r['name']),cv2.IMREAD_GRAYSCALE)
        if gray is None:raise ValueError('Missing lossless patch')
        images.append(gray)
    for _ in range(3):refine_support_boundary(images[0],records[0]['seed'],radius_range=(32,62))
    rows=[]
    for r,gray in zip(records,images):
        started=time.perf_counter();fit,reason=refine_support_boundary(gray,r['seed'],radius_range=(32,62));elapsed=(time.perf_counter()-started)*1000
        rows.append(dict(frame=r['frame'],center=fit['center'] if fit else None,reason=reason,milliseconds=elapsed))
    summary=dict(patches=len(rows),supported=sum(r['center'] is not None for r in rows),
        processing_p50_ms=float(np.quantile([r['milliseconds'] for r in rows],.5)),
        processing_p95_ms=float(np.quantile([r['milliseconds'] for r in rows],.95)),
        cv2_version=cv2.__version__,numpy_version=np.__version__,
        qualification='Selected successful PC recovery cases; independent module call only. No full-video tracking, NPU, camera or end-to-end latency included.')
    a.output.write_text(json.dumps(dict(summary=summary,frames=rows),indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
