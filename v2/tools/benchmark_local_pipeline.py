"""Saved-frame local pipeline: serial versus owned two-process CPU/NPU overlap.

Real NPU is audited co-load; CPU uses frozen SAME-FRAME coarse boxes to isolate
scheduling. Synthetic color patches supply reference. No live camera, app update,
network, display or exposure latency. Latest-mode CPU is checked on its actual
consumed subsequence, never against a different tracking-state history.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
from collections import Counter
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import time
import traceback
import zlib
import cv2
import numpy as np
from local_frame_pool import *
from color_anchor_reference import LocalAnchorReference
from outer_first_tracking import OuterFirstTracker,OuterLocalRefiner,FullOuterSearch,PseudoMappedFallback,OUTER_POLICIES
from tracking_cpu_native import NativeTrackingCircle,SAMPLING_PROFILES
from ellipse_numerics_native import NativeEllipseNumerics
from mandatory_numerics_native import NativeMandatoryNumerics
from paired_boundary_calibration import PairGeometry
from parallel_circle_batches import ParallelCircleBatches
from budgeted_outer_search import BudgetedOuterSearch


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),p50=float(np.median(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v))) if v else dict(n=0)


class Processor:
    def __init__(self,args,fixture):
        cv2.setNumThreads(1);self.args=args;self.fixture=fixture;root=args.bundle
        profile=getattr(args,'circle_profile','baseline')
        self.circle=NativeTrackingCircle(args.circle_library,args.dll_dir,sampling_profile=None if profile in ('baseline','fixed32','local1') else SAMPLING_PROFILES[profile],coordinate_sampling='fixed32' if profile=='fixed32' else 'float');self.numerics=NativeEllipseNumerics(args.numerics_library);self.width=NativeMandatoryNumerics(args.mandatory_library)
        if getattr(args,'parallel_circle_batches',False):self.circle=ParallelCircleBatches(self.circle,parallel_ellipses=getattr(args,'parallel_ellipse_batches',False))
        self.reference=LocalAnchorReference(read(root/'color-model.json'));self.scale=read(root/'scale.json');self.coverage=read(root/'coverage.json');self.geometry=PairGeometry(read(root/'camera.json'));self.envelope=read(root/'envelope.json');self.mapping=read(root/'mapping.json');self.reset()
    def reset(self):
        if hasattr(self.circle,'reset_profile'):self.circle.reset_profile()
        budget=getattr(self.args,'search_budget','baseline')
        self.full=(FullOuterSearch(self.scale,self.coverage,self.circle,self.numerics) if budget=='baseline' else BudgetedOuterSearch(self.scale,self.coverage,self.circle,self.numerics,budget,getattr(self.args,'limited_seed_quorum',3)))
        self.pseudo=PseudoMappedFallback(self.envelope,self.mapping,self.geometry,self.numerics)
        self.tracker=OuterFirstTracker(OuterLocalRefiner(self.scale,self.circle,self.numerics,width_numerics=self.width,require_consensus=getattr(self.args,'circle_profile','baseline')!='local1'),self.full,None if budget=='bounded' else self.pseudo,None if budget=='bounded' else self.full.recover,outer_policy=getattr(self.args,'outer_policy','baseline'),yolo_fallback=getattr(self.args,'yolo_fallback',False));self.last_id=-1
    def reference_step(self,payload):
        gray=payload[:2073600].reshape(1080,1920);patches={};offset=2073600
        for edge,i,roi in self.fixture['patches']:
            x,y,w,h=roi;n=w*h;yp=payload[offset:offset+n].reshape(h,w);uv=payload[offset+n:offset+n+n//2].reshape(h//2,w//2,2);offset+=n*3//2
            patches[tuple(roi)]=(yp,uv)
        if offset!=len(payload):raise ValueError('Payload layout mismatch')
        def patch(roi):
            y,vu=patches[tuple(roi)];return cv2.cvtColorTwoPlane(y,vu,cv2.COLOR_YUV2BGR_NV21)
        ref=self.reference._infer(patch,True);return gray,ref
    def fine_step(self,gray,reference,sample):
        index=sample['frame_id']
        if hasattr(self.circle,'frame_id'):self.circle.frame_id=index
        if index<=self.last_id:raise ValueError('Tracking state advanced out of frame order')
        self.last_id=index;self.full.begin_frame(gray,reference)
        row=self.tracker.step(gray,sample['source_timestamp_ns']/1e9,sample['coarse'],reference,self.full.coverage_provider)
        bearing=self.geometry.center(row['center']) if row['center'] is not None else None
        return dict(frame_id=index,source=row['source'],center=row['center'],alpha_rad=bearing['alpha_x_rad'] if bearing and bearing['available'] else None,
                    reference_valid=reference['valid'],reference_reason=reference['reason'],observation_quality=row['observation_quality'],angle_valid=False,measurement_valid=False,prediction_used=False,algorithm_times_ms=row['times_ms'],attempt_reasons={k:v.get('reason') for k,v in row['attempts'].items()},pseudo_extrapolation_rejected='rejected_for_output' in row['attempts'].get('pseudo',{}))
    def warm(self,payload,sample):
        gray,ref=self.reference_step(payload);self.fine_step(gray,ref,sample);self.reset()

    def profile(self):return self.circle.profile() if hasattr(self.circle,'profile') else []
    def close(self):
        if hasattr(self.circle,'close'):self.circle.close()


class NPULoad:
    def __init__(self,args,fixture):
        self.fake=args.fake_npu;self.samples=fixture['samples'];self.args=args
        if self.fake:return
        from maix import image
        from maixcam2_yolo_raw import RawYOLO26
        expected='5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c'
        if not args.npu_model or sha(args.npu_model)!=expected:raise ValueError('Compiled NPU model missing or changed')
        config=args.output.parent/f'npu-{os.getpid()}.mud'
        config.write_text('[basic]\ntype = axmodel\nmodel_npu = '+str(args.npu_model)+'\nmodel_vnpu = '+str(args.npu_model)+'\n\n[extra]\nmodel_type = yolo26\ntype = detector\ninput_type = rgb\nlabels = steel_ball\ninput_cache = true\noutput_cache = true\ninput_cache_flush = true\noutput_cache_inval = true\nmean = 0,0,0\nscale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n')
        self.detector=RawYOLO26(str(config),integer_boxes=False)
        self.images=[image.load(str(args.bundle/s['tile']),format=image.Format.FMT_RGB888) for s in self.samples]
        for _ in range(12):self.run(0)
    def run(self,index):
        start=time.monotonic_ns()
        if self.fake:
            time.sleep(.005);return dict(milliseconds=(time.monotonic_ns()-start)/1e6,signature=index,count=0)
        objects=self.detector.detect(self.images[index],conf_th=.2,iou_th=.7);kept=[]
        for c in sorted(objects,key=lambda c:-c.score):
            duplicate=False
            for old in kept:
                iw=max(0,min(c.x+c.w,old.x+old.w)-max(c.x,old.x));ih=max(0,min(c.y+c.h,old.y+old.h)-max(c.y,old.y));area=iw*ih;union=c.w*c.h+old.w*old.h-area
                if union>0 and area/union>.7:duplicate=True;break
            if not duplicate:kept.append(c)
        data=np.asarray([[c.x,c.y,c.w,c.h,c.score] for c in kept],np.float32).tobytes()
        return dict(milliseconds=(time.monotonic_ns()-start)/1e6,signature=zlib.crc32(data),count=len(kept))


def load_payloads(args,fixture):
    out=[]
    for sample in fixture['samples']:
        p=args.bundle/sample['payload']
        if sha(p)!=sample['payload_sha256'] or sha(args.bundle/sample['tile'])!=sample['tile_sha256']:raise ValueError('Fixture changed')
        data=np.fromfile(p,np.uint8)
        if len(data)!=fixture['payload_bytes'] or zlib.crc32(data)!=sample['payload_crc32']:raise ValueError('Invalid saved payload')
        out.append(data)
    return out


def serial(args,fixture,subset=None,with_npu=True):
    payloads=load_payloads(args,fixture);processor=Processor(args,fixture);processor.warm(payloads[0],fixture['samples'][0]);npu=NPULoad(args,fixture) if with_npu else None
    ids=list(range(len(payloads))) if subset is None else subset;rows=[];start=time.monotonic_ns()
    for i in ids:
        sample=fixture['samples'][i];offer=time.monotonic_ns();begin=offer
        if zlib.crc32(payloads[i])!=sample['payload_crc32']:raise ValueError('Serial CRC mismatch')
        prepared=time.monotonic_ns();gray,ref=processor.reference_step(payloads[i]);reference_done=time.monotonic_ns();work=npu.run(i) if npu else dict(milliseconds=0.,signature=0,count=0)
        fine_start=time.monotonic_ns();row=processor.fine_step(gray,ref,sample);fine_done=time.monotonic_ns()
        if zlib.crc32(payloads[i])!=sample['payload_crc32']:raise ValueError('Algorithm mutated immutable pixels')
        end=time.monotonic_ns();rows.append(dict(row,offer_ns=offer,done_ns=end,age_ms=(end-offer)/1e6,reference_ms=(reference_done-prepared)/1e6,npu_ms=work['milliseconds'],fine_ms=(fine_done-fine_start)/1e6,crc_and_bookkeeping_ms=((prepared-begin)+(end-fine_done))/1e6,npu_signature=work['signature'],npu_count=work['count']))
    result=dict(rows=rows,wall_ms=(time.monotonic_ns()-start)/1e6,source_rows=[],dropped_ids=[],schedule_skipped_ids=[],verification_only=not with_npu,circle_batches=processor.profile());processor.close();return result


def producer(args,fixture,pool,go,epoch,pipe):
    try:
        cv2.setNumThreads(1);payloads=load_payloads(args,fixture);npu=NPULoad(args,fixture);pipe.send(('ready',dict(pid=os.getpid(),role='producer',affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None)));go.wait();cpu_start=time.process_time_ns();rows=[];skipped=[];i=0;n=len(payloads)
        while i<n:
            deadline=epoch.value+round(i*1e9/args.fps);remaining=(deadline-time.monotonic_ns())/1e9
            if remaining>0:time.sleep(remaining)
            if pool.latest:
                due=int((time.monotonic_ns()-epoch.value)*args.fps/1e9)
                if due>=n:skipped.extend(range(i,n));break
                if due>i:skipped.extend(range(i,due));i=due;deadline=epoch.value+round(i*1e9/args.fps)
            sample=fixture['samples'][i];offer=time.monotonic_ns();lease=pool.acquire_write(i);acquired=time.monotonic_ns()
            pool.buffer(lease)[:]=payloads[i];ready=time.monotonic_ns();pool.publish_pixels(lease,sample['source_timestamp_ns'],offer,ready,sample['payload_crc32'])
            work=npu.run(i);pool.finish_npu(lease,i,work['signature'],work['count'])
            rows.append(dict(frame_id=i,offer_ns=offer,deadline_ns=deadline,prepare_done_ns=ready,producer_wait_ms=(acquired-offer)/1e6,copy_ms=(ready-acquired)/1e6,npu_ms=work['milliseconds'],npu_signature=work['signature'],npu_count=work['count']))
            i+=1
        pool.finish();pipe.send(('done',dict(source_rows=rows,schedule_skipped_ids=skipped,cpu_seconds=(time.process_time_ns()-cpu_start)/1e9)))
    except BaseException:pool.stop();pipe.send(('error',traceback.format_exc()))
    finally:pipe.close()


def consumer(args,fixture,pool,go,epoch,pipe):
    processor=None
    try:
        cv2.setNumThreads(1);processor=Processor(args,fixture);warm=np.fromfile(args.bundle/fixture['samples'][0]['payload'],np.uint8);processor.warm(warm,fixture['samples'][0]);pipe.send(('ready',dict(pid=os.getpid(),role='consumer',affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None)));go.wait();cpu_start=time.process_time_ns();rows=[]
        while True:
            lease=pool.claim()
            if lease is None:break
            begin=time.monotonic_ns();meta=pool.snapshot(lease);sample=fixture['samples'][lease.frame_id];payload=pool.buffer(lease)
            if meta[STAMP]!=sample['source_timestamp_ns'] or zlib.crc32(payload)!=meta[CRC]:raise RuntimeError('Frame pairing or pre-read CRC mismatch')
            checked=time.monotonic_ns();gray,ref=processor.reference_step(payload);referenced=time.monotonic_ns()
            joined=pool.join_npu(lease);fine_start=time.monotonic_ns();row=processor.fine_step(gray,ref,sample);fine_done=time.monotonic_ns()
            if zlib.crc32(payload)!=meta[CRC]:raise RuntimeError('In-use payload overwritten during computation')
            end=time.monotonic_ns();pool.release(lease)
            rows.append(dict(row,offer_ns=meta[OFFER],done_ns=end,age_ms=(end-meta[OFFER])/1e6,reference_ms=(referenced-checked)/1e6,fine_ms=(fine_done-fine_start)/1e6,
                queue_wait_ms=(begin-meta[PUBLISH])/1e6,join_wait_ms=(fine_start-referenced)/1e6,reference_npu_overlap_ms=max(0,min(referenced,joined[NPU_TIME])-checked)/1e6,
                crc_and_bookkeeping_ms=((checked-begin)+(end-fine_done))/1e6,npu_signature=joined[NPU_SIG],npu_count=joined[NPU_COUNT],scheduled_age_ms=(end-epoch.value-lease.frame_id*1e9/args.fps)/1e6))
        pipe.send(('done',dict(rows=rows,done_ns=time.monotonic_ns(),cpu_seconds=(time.process_time_ns()-cpu_start)/1e9,circle_batches=processor.profile())))
    except BaseException:pool.stop();pipe.send(('error',traceback.format_exc()))
    finally:
        if processor is not None:processor.close()
        pipe.close()


def parallel(args,fixture):
    ctx=mp.get_context('spawn');pool=LocalFramePool(ctx,fixture['payload_bytes'],len(fixture['samples']),slots=3,latest=args.mode=='latest');go=ctx.Event();epoch=ctx.Value('q',0,lock=False)
    parent_a,child_a=ctx.Pipe(duplex=False);parent_b,child_b=ctx.Pipe(duplex=False)
    workers=[ctx.Process(target=producer,args=(args,fixture,pool,go,epoch,child_a)),ctx.Process(target=consumer,args=(args,fixture,pool,go,epoch,child_b))]
    for worker in workers:worker.start()
    child_a.close();child_b.close();pipes=[parent_a,parent_b];ready=set();ready_info={};done={};start=time.monotonic();phase='startup'
    try:
        while len(done)<2:
            for i,pipe in enumerate(pipes):
                if i in done:continue
                if pipe.poll(.02):
                    kind,data=pipe.recv()
                    if kind=='error':raise RuntimeError(data)
                    if kind=='ready':ready.add(i);ready_info[i]=data
                    if kind=='done':done[i]=data
            if len(ready)==2 and not go.is_set():epoch.value=time.monotonic_ns();go.set();phase='processing';start=time.monotonic()
            if time.monotonic()-start>(30 if phase=='startup' else 120):raise TimeoutError('Worker '+phase+' timeout')
            for i,worker in enumerate(workers):
                if worker.exitcode is not None and worker.exitcode!=0:raise RuntimeError('Worker exited '+str(worker.exitcode))
        for worker in workers:worker.join(3.)
        return dict(rows=done[1]['rows'],source_rows=done[0]['source_rows'],schedule_skipped_ids=done[0]['schedule_skipped_ids'],dropped_ids=list(pool.drop_ids[:pool.drop_count.value]),wall_ms=(done[1]['done_ns']-epoch.value)/1e6,workers=ready_info,worker_cpu_seconds={i:done[i]['cpu_seconds'] for i in done},circle_batches=done[1]['circle_batches'])
    finally:
        pool.stop();go.set()
        for worker in workers:
            worker.join(2.)
            if worker.is_alive():worker.terminate();worker.join(1.)
        for pipe in pipes:pipe.close()


def comparison(rows,control):
    if [r['frame_id'] for r in rows]!=[r['frame_id'] for r in control]:raise ValueError('Comparison uses different state history')
    changes=[];max_delta=0.
    for a,b in zip(rows,control):
        if a['source']!=b['source'] or a['attempt_reasons']!=b['attempt_reasons'] or (a['center'] is None)!=(b['center'] is None):changes.append(a['frame_id']);continue
        if a['center'] is not None:max_delta=max(max_delta,float(np.linalg.norm(np.asarray(a['center'])-b['center'])))
    return dict(frames=len(rows),source_or_reason_changes=changes,max_center_delta_px=max_delta,match=not changes and max_delta<1e-6)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--mode',choices=['serial','lossless','latest'],required=True)
    for key in ['circle-library','numerics-library','mandatory-library']:p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--parallel-circle-batches',action='store_true')
    p.add_argument('--parallel-ellipse-batches',action='store_true')
    p.add_argument('--search-budget',choices=['baseline','tiered','bounded'],default='baseline')
    p.add_argument('--limited-seed-quorum',type=int,choices=[1,2,3],default=3)
    p.add_argument('--circle-profile',choices=list(SAMPLING_PROFILES),default='baseline')
    p.add_argument('--outer-policy',choices=OUTER_POLICIES,default='baseline')
    p.add_argument('--yolo-fallback',action='store_true')
    p.add_argument('--dll-dir',type=Path,action='append',default=[]);p.add_argument('--npu-model',type=Path);p.add_argument('--fake-npu',action='store_true');p.add_argument('--fps',type=float,default=60);p.add_argument('--serial-control',type=Path);a=p.parse_args();cv2.setNumThreads(1)
    if a.output.exists() or not 1<=a.fps<=120:p.error('Invalid output/cadence')
    if a.parallel_ellipse_batches and not a.parallel_circle_batches:p.error('Ellipse lanes require the shared CPU batch executor')
    if a.outer_policy!='baseline' and a.search_budget!='baseline':p.error('Do not combine scheduling and search-budget experiments')
    fixture=read(a.bundle/'fixture.json')
    for name,value in fixture.get('algorithm_sha256',{}).items():
        if sha(a.bundle/name)!=value:raise ValueError('Bundle source mismatch: '+name)
    result=serial(a,fixture) if a.mode=='serial' else parallel(a,fixture)
    rows=result['rows'];ids=[r['frame_id'] for r in rows]
    if ids!=sorted(set(ids)):raise ValueError('Out-of-order or duplicate output')
    if a.mode=='lossless' and ids!=list(range(len(fixture['samples']))):raise ValueError('Lossless run dropped input')
    if a.mode=='latest':
        expected=set(range(len(fixture['samples'])))
        if set(ids)|set(result['dropped_ids'])|set(result['schedule_skipped_ids'])!=expected:raise ValueError('Frame accounting incomplete')
        if len(ids)+len(result['dropped_ids'])+len(result['schedule_skipped_ids'])!=len(expected):raise ValueError('Frame counted twice')
        reference=serial(a,fixture,ids,with_npu=False);result['same_subsequence_verification']=comparison(rows,reference['rows'])
    elif a.serial_control:result['serial_verification']=comparison(rows,read(a.serial_control)['rows'])
    names=['local_frame_pool.py','benchmark_local_pipeline.py','parallel_circle_batches.py','budgeted_outer_search.py','scale_guided_boundary.py','color_anchor_reference.py','outer_first_tracking.py','tracking_cpu_native.py','maixcam2_yolo_raw.py']
    result.update(scope=__doc__,mode=a.mode,search_budget=a.search_budget,limited_seed_quorum=a.limited_seed_quorum,circle_profile=a.circle_profile,outer_policy=a.outer_policy,yolo_center_fallback=a.yolo_fallback,fake_npu=a.fake_npu,parallel_circle_batches=a.parallel_circle_batches,parallel_ellipse_batches=a.parallel_ellipse_batches,fixture_sha256=sha(a.bundle/'fixture.json'),source_sha256={n:sha(Path(__file__).parent/n) for n in names},environment=dict(platform=platform.platform(),python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,cpu_count=os.cpu_count()),
        summary=dict(input_frames=len(fixture['samples']),output_frames=len(rows),throughput_hz=len(rows)*1000/result['wall_ms'],wall_ms=result['wall_ms'],dropped=len(result['dropped_ids']),schedule_skipped=len(result['schedule_skipped_ids']),sources=dict(Counter(r['source'] for r in rows)),age_ms=stats([r['age_ms'] for r in rows]),reference_ms=stats([r['reference_ms'] for r in rows]),fine_ms=stats([r['fine_ms'] for r in rows]),
                     queue_wait_ms=stats([r['queue_wait_ms'] for r in rows if 'queue_wait_ms' in r]),join_wait_ms=stats([r['join_wait_ms'] for r in rows if 'join_wait_ms' in r]),producer_wait_ms=stats([r['producer_wait_ms'] for r in result['source_rows']]),npu_ms=stats([r['npu_ms'] for r in result['source_rows']] if result['source_rows'] else [r['npu_ms'] for r in rows])))
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(summary=result['summary'],verification=result.get('serial_verification',result.get('same_subsequence_verification')))),flush=True)


if __name__=='__main__':main()
