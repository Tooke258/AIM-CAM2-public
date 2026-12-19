"""Sampled camera replay, every computed state/latency, and measured GC windows."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from render_boundary_comparisons import Video


def text(im,value,x,y,size=.65,color=(230,230,230)):
    cv2.putText(im,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(exist_ok=False);cv2.setNumThreads(1)
    read=lambda name:json.loads((a.input/name).read_text())
    rows,producer,meta,s=read('observations.json'),read('producer.json'),read('preview.json'),read('summary.json')
    assert len(rows)==len(producer)==s['frames']
    preview_w,preview_h=meta['size']
    data=np.memmap(a.input/'preview.bgr',np.uint8,mode='r').reshape(-1,preview_h,preview_w,3)
    roi_x,roi_y,roi_w,roi_h=s['config']['fixture']['crop_xywh']
    vx,vy,vw,vh=meta.get('image_rect',[0,0,preview_w,preview_h])
    first,last=rows[0]['pts'],rows[-1]['pts']
    def x(ns):return round(240+(ns-first)/(last-first)*1640)
    base=np.full((1080,1920,3),(20,25,31),np.uint8)
    cfg=s['config']
    crc='OFF' if cfg.get('roi_crc_enabled') is False else 'ON'
    preview='post capture' if cfg.get('preview_deferred') else ('after release' if cfg.get('preview_after_release') else 'inside slot')
    gc_mode='cycle GC deferred' if cfg.get('cycle_gc_deferred') else 'GC ON'
    priority=f' | A nice {cfg["producer_nice"]}' if cfg.get('producer_nice') is not None else ''
    text(base,f'CAM2 | {a.input.name} | ROI CRC {crc} | preview {preview} | {gc_mode}{priority}',20,30,.8)
    text(base,'Current ball center / angle remain uncalibrated. Preview sampled; all computed states plotted.',20,1064,.6)
    for i,r in enumerate(rows):
        color=(90,220,110) if r['raw_glint_center'] is not None else (60,60,220)
        cv2.line(base,(x(r['pts']),580),(x(rows[min(i+1,len(rows)-1)]['pts']),580),color,19)
    # More source frames than plot columns: paint missing ticks last, so a
    # neighboring observed frame cannot overwrite a short missing interval.
    merged=[r for r in rows if r.get('duplicate_glint_boxes',0)>0]
    for r in merged:cv2.line(base,(x(r['pts']),552),(x(r['pts']),564),(240,210,60),2)
    missing=[r for r in rows if r['raw_glint_center'] is None]
    for r in missing:cv2.line(base,(x(r['pts']),566),(x(r['pts']),594),(60,60,240),2)
    text(base,'All states',20,587)
    text(base,f'Missing glint {len(missing)} / {len(rows)} frames',1430,625,.55)
    text(base,'States: '+json.dumps(s['states']),20,1040,.5)
    for values,label,top,bottom,color in [([r['source_age_ms'] for r in rows],'Read -> result / ms',655,800,(50,190,255)),
                                        ([r['slot_wait_ms'] for r in producer],'Slot wait / ms',865,1010,(255,190,70))]:
        limit=max(20,10*np.ceil(max(values)/10))
        text(base,label,20,top+25);text(base,f'0 .. {limit:.0f}',20,top+60,.6)
        cv2.rectangle(base,(240,top),(1880,bottom),(80,80,80),1)
        points=np.array([(x(r['pts']),round(bottom-v/limit*(bottom-top))) for r,v in zip(rows,values)],np.int32)
        cv2.polylines(base,[points],False,color,1)
        for role,gc_color in [('consumer',(80,80,240)),('producer',(220,100,220))]:
            for event in read(role+'-gc.json')['events']:
                if event['ms']<1 or event['end_ns']<first or event['begin_ns']>last:continue
                left,right=max(240,x(event['begin_ns'])),min(1880,x(event['end_ns']))
                cv2.line(base,(left,top),(max(left,right),top),gc_color,5)
    text(base,'Red ticks: CPU1 GC >=1ms | Magenta ticks: CPU0 GC >=1ms | No measurements removed',240,625,.6)
    writer=Video(a.output/'gc-latency-status.mp4')
    for j,sample in enumerate(meta['samples']):
        index=sample['frame'];r=rows[index];canvas=base.copy()
        preview=cv2.resize(data[sample['preview_index']],(1920,384))
        def screen(point):return (round((vx+(point[0]-roi_x)*vw/roi_w)*1920/preview_w),round((vy+(point[1]-roi_y)*vh/roi_h)*384/preview_h))
        if r.get('chosen_coarse'):
            box=r['chosen_coarse']['box'];cv2.rectangle(preview,screen(box[:2]),screen(box[2:]),(60,190,245),2)
        if r.get('identity_evidence'):
            for k,c in enumerate(r['identity_evidence']['gate']['tested']):
                box=c['box'];cv2.rectangle(preview,screen(box[:2]),screen(box[2:]),(235,140,70) if k%2 else (70,110,230),1)
        if r['raw_glint_center'] is not None:cv2.drawMarker(preview,screen(r['raw_glint_center']),(90,240,110),cv2.MARKER_CROSS,24,2)
        canvas[80:464]=preview
        text(canvas,f'F{index:05d} | {r["state"]} | {r["reason"]}',20,65,.7)
        text(canvas,f'{s["read_cadence"]["hz"]:.2f} Hz | latency {r["source_age_ms"]:.2f} ms | slot wait {producer[index]["slot_wait_ms"]:.2f} ms',20,500,.75)
        text(canvas,'RAW glint: '+str(r['raw_glint_center']),20,537,.65)
        if cfg.get('merge_shared_glint'):
            text(canvas,f'Cyan ticks: shared-component merges {len(merged)} | current {r.get("duplicate_glint_boxes",0)}',950,537,.6)
        if r.get('stage_profile'):
            cpu=r['stage_profile']['stages']['compute_total']['thread_cpu_ms']
            rq=r['stage_profile']['thread_counters'].get('sched_runqueue_ns')
            label='n/a' if rq is None else f'{rq/1e6:.2f} ms'
            text(canvas,f'B compute CPU {cpu:.2f} ms | frame runnable wait {label}',950,500,.6)
        elif r.get('light_profile'):
            light=r['light_profile']
            text(canvas,f'B compute CPU {light["thread_cpu_ms"]:.2f} ms | runnable wait {light["sched_runqueue_ns"]/1e6:.2f} ms',950,500,.6)
        if producer[index].get('light_profile'):
            light=producer[index]['light_profile']
            text(canvas,f'A compute CPU {light["thread_cpu_ms"]:.2f} ms | runnable wait {light["sched_runqueue_ns"]/1e6:.2f} ms',950,65,.6)
        cv2.line(canvas,(x(r['pts']),555),(x(r['pts']),1025),(240,240,240),1)
        writer.push(canvas,(sample['source_ns']-first)/1e9,'live')
        if j in (0,len(meta['samples'])//2,len(meta['samples'])-1):cv2.imwrite(str(a.output/f'F{index:05d}.jpg'),canvas)
    result=writer.close();result.update(computed_frames=len(rows),all_states_and_latencies_plotted=True,preview_subsampled=True)
    (a.output/'export.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))


if __name__=='__main__':main()
