"""PC-only conversion of full JSONL/raw-preview logs for the existing replay."""
import argparse
import json
from pathlib import Path
import shutil
import cv2
import numpy as np
from continuous_trace import validate_streams
from live_glint_pipeline import cadence
from benchmark_glint_native import stats
from slot_preview import SlotPreview
from roi_geometry import fit_rect


def materialize(source,destination):
    count=validate_streams(source)
    summary=json.loads((source/'summary.json').read_text())
    assert summary['completed'] and count==summary['frames']
    read=lambda name:[json.loads(line) for line in (source/name).read_text().splitlines()]
    rows,producer=read('observations.jsonl'),read('producer.jsonl')
    destination.mkdir(parents=True,exist_ok=False)
    shutil.copy2(source/'summary.json',destination/'board-summary.json')
    summary.update(quantiles_approximate=False,
                   output_cadence=cadence([r['done_ns'] for r in rows]),read_cadence=cadence([r['source_ns'] for r in producer]))
    for key in ['source_age_ms','b_total_ms','npu_forward_ms','preview_copy_ms']:
        summary[key]=stats([r[key] for r in rows])
    for key in ['frame_to_shared_ms','frame_access_ms','roi_convert_ms','rgb_input_ms']:
        summary[key]=stats([r[key] for r in producer])
    meta=json.loads((source/'preview.json').read_text())
    samples=read('preview-samples.jsonl')
    assert len(samples)==meta['sample_count']==summary['previews']
    shape=meta['raw_shape'];size=int(np.prod(shape))
    assert (source/'preview.raw').stat().st_size==len(samples)*size
    assert all(s['preview_index']==i and s['source_ns']==rows[s['frame']]['pts'] for i,s in enumerate(samples))
    with (destination/'preview.bgr').open('wb') as file:
        if samples:
            pixels=np.memmap(source/'preview.raw',np.uint8,mode='r',shape=(len(samples),*shape))
            raw=bgr=None
            try:
                for raw in pixels:
                    bgr=cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21) if meta['encoding']=='NV21' else raw
                    file.write(SlotPreview.render(bgr,None))
            finally:
                raw=bgr=None
                pixels._mmap.close()
    preview=dict(size=[650,130],samples=samples,requested_hz=meta['requested_hz'],
                 source_crop_xywh=summary['config']['fixture']['crop_xywh'],
                 image_rect=fit_rect(*summary['config']['fixture']['crop_xywh'][2:],650,130),
                 finalization=dict(streaming=True,materialized_on_pc=True))
    for name,value in [('observations.json',rows),('producer.json',producer),('summary.json',summary),('preview.json',preview)]:
        (destination/name).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    for name in ['producer-gc.json','consumer-gc.json']:
        shutil.copy2(source/name,destination/name)
    return dict(frames=count,preview_samples=len(samples),output=str(destination))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(materialize(a.input,a.output)))


if __name__=='__main__':main()
