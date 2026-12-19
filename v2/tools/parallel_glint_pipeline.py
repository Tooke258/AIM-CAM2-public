"""Standalone glint-first App pipeline; one CPU1 camera/glint owner, CPU0 NPU.

No camera, network, worker or device SDK is created on import. The test/replay
entry can inject a saved-frame source and never touches the camera or lamp.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from collections import Counter,deque
from dataclasses import replace
from pathlib import Path
import hashlib,json,time
import cv2
from async_yolo import LatestYolo
from borrowed_nv21 import BorrowedNv21
from camera_controls import configure_capture
from continuous_trace import ConsumerSummary,JsonlWriter,PreviewWriter,Cadence,Histogram,validate_streams
from direct_glint_nv21 import Nv21DirectGlint
from direct_white_glint import DirectGlintConfig
from glint_priority_tracker import GlintPriorityTracker
from glint_result_stream import ResultPublisher
from live_glint_pipeline import parse_arguments
from nv21_front_native import Nv21Front
from nv21_roi_shared import Nv21RoiWriter
from parallel_glint_runtime import ParallelRuntimeScope,create_managed_backend,write_json
from roi_geometry import validate_roi,scene_for_roi,fit_rect
from roi_screen_preview import RoiScreenPreview
from slot_preview import SlotPreview
from tracking_runtime import RuntimeMemory
from light_schedule import LightThreadProbe,thread_inventory

BASELINE_MODEL_SHA256='5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c'

def pinned_model_sha256(path,expected=None):
    expected=BASELINE_MODEL_SHA256 if expected is None else expected
    if not isinstance(expected,str) or len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Explicit lowercase model SHA256 required')
    actual=hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual!=expected:raise ValueError('Unexpected model')
    return actual


class CameraSource:
    def __init__(self,args):
        from maix import app,camera,image
        from camera_light import get_light
        self.app=app;self.image=image;self.cam=None;self.writer=Nv21RoiWriter([1920,1080],args.roi)
        self.lamp=get_light()
        try:
            if args.light!='keep':self.lamp.value(args.light=='on')
            self.cam=camera.Camera(width=1920,height=1080,format=image.Format.FMT_YVU420SP,fps=args.fps,buff_num=2)
            self.cam.skip_frames(60)
            controls=configure_capture(self.cam,args.fps,args.exposure_us,args.gain)
            self.info=dict(kind='camera',timestamp_reference='camera.read return, not exposure',source_size=[1920,1080],
                encoding='NV21',hardware_crop=False,capture_controls=controls,ai_isp_config=app.get_sys_config_kv('npu','ai_isp','__MISSING__'),
                ai_isp_workmode=self.cam.get_aiisp_workmode(),light_readback=self.lamp.value())
            self.cam.skip_frames(8)
        except BaseException:
            self.close();raise

    def read(self):
        begin=time.monotonic_ns();frame=self.cam.read(block=True,block_ms=500);read_ns=time.monotonic_ns()
        if frame is None or (frame.width(),frame.height())!=(1920,1080):raise RuntimeError('Camera timeout or mode change')
        borrowed=BorrowedNv21(frame,self.image.image2cv);accessed=time.monotonic_ns()
        raw=self.writer.extract(borrowed.raw);copied=time.monotonic_ns()
        return raw,dict(read_ns=read_ns,read_call_ms=(read_ns-begin)/1e6,
            frame_access_ms=(accessed-read_ns)/1e6,roi_copy_ms=(copied-accessed)/1e6)

    def need_exit(self):return self.app.need_exit()

    def close(self):
        if self.cam is not None:self.cam.close();self.cam=None


def observation_row(result,roi,read_ns,done_ns,begin_ns,offer_ms):
    """Keep AIMO v1 states; associate current glint without inventing a YOLO box."""
    point=result['raw_glint_center'];current=point is not None
    coarse=result.get('coarse_observation')
    if coarse is not None:
        coarse=dict(coarse,pixel_full=[coarse['pixel_roi'][0]+roi[0],coarse['pixel_roi'][1]+roi[1]],
                    age_at_result_ms=(done_ns-coarse['source_read_ns'])/1e6,
                    transport='local JSON research only; not encoded as an AIMO v1 glint')
    return dict(frame=result['frame'],pts=read_ns,time_s=read_ns/1e9,time_base=[1,1_000_000_000],
        coarse_observation=coarse,
        raw_glint_center=[point[0]+roi[0],point[1]+roi[1]] if current else None,
        coarse_center=None,chosen_coarse=None,current_association=current,association_source='current_glint' if current else None,
        state='FINE' if result['state']=='TRACKING' else result['state'],tracking_state=result['state'],
        stage=result['stage'],reason=result['reason'],lock_reason=result['reason'],async_yolo=dict(result['async_yolo']),
        selected=result['selected'],prediction_used=False,measurement_valid=False,angle_valid=False,ball_center_valid=False,
        done_ns=done_ns,source_age_ms=(done_ns-read_ns)/1e6,b_total_ms=(done_ns-begin_ns)/1e6,
        npu_forward_ms=0.,npu_offer_ms=offer_ms,npu_timing_scope='asynchronous; not a per-frame forward duration',
        preview_copy_ms=0.,transport_sequence=result['frame'],slot_generation=result['frame']//2+1)


def run(args,control_stop=None,source=None,branch_factory=LatestYolo,frontend_factory=Nv21Front,source_factory=None,tracker_factory=None):
    a=args;roi=validate_roi(a.roi);x,y,w,h=roi
    if not a.front_library:raise ValueError('Parallel App requires native NV21 frontend')
    if a.camera_bgr or a.ivps_library or a.ivps_hardware:raise ValueError('Parallel App uses SDK NV21 source only')
    if a.stage_profile:raise ValueError('Use --light-profile for this pipeline')
    if a.legacy_glint_identity:raise ValueError('Legacy duplicate-box gate is not a glint-first mode')
    if a.output.exists():raise FileExistsError(a.output)
    a.output.mkdir(parents=True)
    before_affinity=os.sched_getaffinity(0);branch=scope=screen=publisher=preview=trace=producer=source_owner=light=None
    summary=None;cleanup_errors=[];runtime_info=None;components=None
    def cleanup(name,fn):
        try:return fn()
        except BaseException as error:cleanup_errors.append(dict(resource=name,error=repr(error)));return None
    try:
        os.sched_setaffinity(0,{1});cv2.setNumThreads(1)
        front=frontend_factory(a.front_library,w,h)
        scene=scene_for_roi(roi);corridor=[scene[0]-x,scene[1]-y,scene[2]-x,scene[3]-y]
        white_native=getattr(a,'direct_white_native',False)
        component_library=getattr(a,'direct_component_library',None)
        if component_library:
            if not white_native:raise ValueError('Native direct components require --direct-white-native')
            from direct_white_native import NativeDirectWhite
            components=NativeDirectWhite(component_library)
        batch_filter=getattr(a,'batch_component_filter',False)
        detector_config=DirectGlintConfig(maximum_area=256,minimum_mean_excess=getattr(a,'direct_min_mean_excess',12.),batch_component_filter=batch_filter)
        make_tracker=tracker_factory or GlintPriorityTracker
        tracker=make_tracker(corridor,detector=Nv21DirectGlint(front,white_native=white_native,component_detector=components),detector_config=detector_config)
        model_sha=pinned_model_sha256(a.npu_model,getattr(a,'expected_npu_model_sha256',None))
        mud=a.output/'parallel.mud'
        mud.write_text('[basic]\ntype=axmodel\nmodel_npu='+str(a.npu_model.resolve())+'\nmodel_vnpu='+str(a.npu_model.resolve())+
            '\n\n[extra]\nmodel_type=yolo26\ninput_type=rgb\nlabels=steel_ball\ninput_cache=true\noutput_cache=true\ninput_cache_flush=true\noutput_cache_inval=true\n')
        branch=branch_factory((h*3//2,w),create_managed_backend,dict(model=str(mud),frontend_library=str(a.front_library.resolve()),width=w,height=h,
            runtime_path=str(a.output/'npu-runtime.json'),precollect=a.precollect,freeze=a.freeze_cycle_gc,defer=a.defer_cycle_gc,nice=a.producer_nice),cpu=0)
        npu_info=branch.start()
        source_owner=source if source is not None else (source_factory or CameraSource)(a)
        source_info=dict(source_owner.info)
        result_nice=getattr(a,'result_nice',None)
        if result_nice is None:result_nice=getattr(a,'capture_nice',None)
        config=dict(algorithm='glint-first-v3+parallel-npu',requested_fps=a.fps,fps_requested=a.fps,roi=roi,source=source_info,
            fixture=dict(crop_xywh=roi,scene_xyxy=scene),
            cpu_roles={'0':'NPU preparation/inference/decoding','1':'camera read, ROI ownership, glint tracking, publication'},
            npu=npu_info,front_library_sha256=hashlib.sha256(a.front_library.read_bytes()).hexdigest(),model_sha256=model_sha,
            roi_crop='software',gc_precollect=a.precollect,startup_gc_frozen=a.freeze_cycle_gc,cycle_gc_deferred=a.defer_cycle_gc,
            producer_nice=a.producer_nice,capture_nice=getattr(a,'capture_nice',None),result_nice=result_nice,
            result_handoff_ms=getattr(a,'result_handoff_ms',0.),
            result_wakeup=getattr(a,'result_wakeup','event'),
            result_timing_capacity=getattr(a,'result_timing_capacity',0),
            warmup_state=getattr(a,'warmup_state','fresh'),
            recovery_policy=getattr(a,'recovery_policy','full_search'),
            direct_white_native=white_native,
            direct_component_backend='cpp' if components else 'python',
            direct_component_library_sha256=hashlib.sha256(Path(component_library).read_bytes()).hexdigest() if components else None,
            expected_npu_model_sha256=getattr(a,'expected_npu_model_sha256',None) or BASELINE_MODEL_SHA256,
            batch_component_filter=batch_filter,
            direct_minimum_mean_excess=detector_config.minimum_mean_excess,
            cooperative_publication_yield=getattr(a,'cooperative_publication_yield',False),
            nice_ui_target='producer_nice: CPU0 NPU main; capture_nice: CPU1 camera/glint main; result_nice: CPU1 socket owner',timestamp_reference=source_info['timestamp_reference'])
        trace=JsonlWriter(a.output/'observations.jsonl');producer=JsonlWriter(a.output/'producer.jsonl')
        preview=SlotPreview((h*3//2,w),a.preview_hz,after_release=True,spool=PreviewWriter(a.output,(h*3//2,w)))
        if a.screen_preview:screen=RoiScreenPreview(a.output/'roi-screen.bin',roi=roi,scene=scene)
        result_config=dict(enabled=a.result_output,bind=a.result_bind,port=a.result_port,max_age_ms=a.result_max_age_ms,
            ack_timeout_ms=a.result_ack_timeout_ms,roi_xywh=roi,worker_nice=result_nice,handoff_ms=getattr(a,'result_handoff_ms',0.),
            wakeup_mode=getattr(a,'result_wakeup','event'),timing_capacity=getattr(a,'result_timing_capacity',0))
        publisher=ResultPublisher(result_config,a.result_status or a.output/'result-status.json',
            dict(requested_fps=a.fps,model_sha256=model_sha,exposure_us=a.exposure_us,gain=a.gain,initial_light=a.light,
                algorithm=config['algorithm'],current_association='current_glint_component; no per-frame YOLO required'))
        aggregate=ConsumerSummary();read_cadence=Cadence();stages=Counter();over30=over60=0;coarse_frames=0
        metrics={key:Histogram() for key in ('frame_access_ms','roi_copy_ms','npu_offer_ms','glint_ms')}
        memory=RuntimeMemory(max_samples=600);tail=deque(maxlen=128)
        scope=ParallelRuntimeScope(a.output/'main-runtime.json',a.precollect,a.freeze_cycle_gc,a.defer_cycle_gc,getattr(a,'capture_nice',None))
        runtime_info=scope.start()
        if a.light_profile:light=LightThreadProbe()
        write_json(a.output/'ready.json',dict(config,main_runtime=dict(priority=runtime_info['priority'],gc_window=runtime_info['gc_window'])))
        print('READY',a.output,flush=True)
        # NPU warms its own backend. No NPU request is submitted during camera
        # warmup, so preserving local history cannot introduce old NPU IDs.
        warmup=[];rebase=None;preserve=getattr(a,'warmup_state','fresh')=='preserve'
        if getattr(a,'warmup_frames',0):
            warm_tracker=tracker if preserve else make_tracker(corridor,detector=Nv21DirectGlint(front,white_native=white_native,component_detector=components),detector_config=detector_config)
            for warm_index in range(a.warmup_frames):
                raw,meta=source_owner.read();read_ns=int(meta['read_ns'])
                result=warm_tracker.step(raw,warm_index,read_ns);done=time.monotonic_ns()
                warmup.append(dict(frame=warm_index,read_ns=read_ns,done_ns=done,
                    read_result_ms=(done-read_ns)/1e6,raw_glint_center=result['raw_glint_center'],
                    state=result['state'],stage=result['stage'],published=False))
            if preserve:
                rebase=dict(offset=tracker.rebase_frame_sequence(0),last_observed_read_ns=tracker.observed_pts,
                            timestamp_changed=False,history_only=True,NPU_warmup_requests=0)
            del warm_tracker
        write_json(a.output/'warmup.json',dict(requested_frames=getattr(a,'warmup_frames',0),
            frames=warmup,separate_tracker=not preserve,published=False,
            initialization_recovery_policy='full_search',formal_recovery_policy=getattr(a,'recovery_policy','full_search'),
            tracking_state_preserved=preserve and bool(warmup),sequence_rebase=rebase))
        tracker.config=replace(tracker.config,recovery_policy=getattr(a,'recovery_policy','full_search'))
        write_json(a.output/'capture-window-start.json',thread_inventory())
        epoch=time.monotonic_ns();deadline=epoch+round(a.seconds*1e9) if a.seconds else None;index=0;stop_reason='duration'
        while deadline is None or time.monotonic_ns()<deadline:
            if (control_stop is not None and control_stop.is_set()) or (a.app_exit and source_owner.need_exit()):stop_reason='requested';break
            try:raw,meta=source_owner.read()
            except StopIteration:
                stop_reason='requested' if (control_stop is not None and control_stop.is_set()) or (a.app_exit and source_owner.need_exit()) else 'source_end'
                break
            read_ns=int(meta['read_ns']);begin=time.monotonic_ns()
            if light:light.begin(begin)
            admitted=branch.offer(raw,index,read_ns);offered=time.monotonic_ns()
            result=tracker.step(raw,index,read_ns,async_yolo=branch.lookup);done=time.monotonic_ns()
            row=observation_row(result,roi,read_ns,done,begin,(offered-begin)/1e6)
            row.update(npu_admitted=admitted,frame_access_ms=meta['frame_access_ms'],roi_copy_ms=meta['roi_copy_ms'])
            coarse_frames+=row.get('coarse_observation') is not None
            if light:row['light_profile']=light.finish(done)
            over30+=row['source_age_ms']>1000/30;over60+=row['source_age_ms']>1000/60
            read_cadence.add(read_ns);stages[row['stage']]+=1
            for key,hist in metrics.items():hist.add((done-offered)/1e6 if key=='glint_ms' else row[key])
            sample=dict(frame=index,pts=read_ns)
            screen_sample=screen.snapshot(raw,row) if screen else None
            row.update(preview.complete(raw,sample,front,lambda:None))
            if screen:screen.submit(screen_sample)
            publisher.offer(row)
            if getattr(a,'cooperative_publication_yield',False):time.sleep(0)
            # Compact audit: selected component/rects/counts survive, full candidate graphs do not.
            row['searches']=[dict(stage=s['stage'],rect=s['rect'],reason=s['reason'],candidate_count=len(s['candidates'])) for s in result['searches']]
            aggregate.add(row);trace.submit(row);tail.append(row)
            producer.submit(dict(frame=index,source_ns=read_ns,frame_to_shared_ms=(begin-read_ns)/1e6,
                roi_convert_ms=meta['roi_copy_ms'],rgb_input_ms=0.,**{k:v for k,v in meta.items() if k!='read_ns'}))
            index+=1;memory.sample(len(tail),preview.retained_bytes)
        acquisition_end=time.monotonic_ns()
        write_json(a.output/'capture-window-end.json',thread_inventory())
        # Stop NPU before collecting final evidence. Stop cancels any pending hint only.
        branch_info=branch.close();branch=None;write_json(a.output/'npu-branch.json',branch_info)
        if branch_info['failed'] or branch_info['forced_stop']:raise RuntimeError('NPU branch did not close cleanly')
        source_owner.close();source_owner=None
        if screen:screen.close();screen=None
        output_info=publisher.close();publisher=None
        write_json(a.output/'result-output.json',output_info)
        trace_info=trace.close();producer_info=producer.close()
        preview_info=preview.materialize(front)
        count=validate_streams(a.output)
        if count!=index:raise RuntimeError('Output accounting mismatch')
        summary=dict(aggregate.result(),config=config,completed=True,stop_reason=stop_reason,requested_seconds=a.seconds,
            acquisition_seconds=(acquisition_end-epoch)/1e9,read_cadence=read_cadence.result(),stages=dict(stages),
            over_33ms=over30,over_16ms=over60,npu_branch=branch_info,result_output=output_info,
            frames=index,warmup_frames=len(warmup),typed_coarse_frames=coarse_frames,typed_coarse_transport='local JSON only',
            tracking_counts=output_info['tracking'],
            previews=preview.sample_count,quantiles_approximate=True,unique_exposure_frames_verified=False,
            application_discarded_reads=0,**{k:hist.result() for k,hist in metrics.items()})
        write_json(a.output/'preview.json',dict(streaming=True,encoding='NV21',raw_shape=[h*3//2,w],source_crop_xywh=roi,
            sample_count=preview.sample_count,requested_hz=a.preview_hz,image_rect=fit_rect(w,h,650,130),finalization=preview_info))
        write_json(a.output/'observations-tail.json',list(tail));write_json(a.output/'writer-status.json',dict(trace=trace_info,producer=producer_info))
        write_json(a.output/'memory.json',memory.result());write_json(a.output/'summary.json',summary)
        print('COMPLETED',json.dumps(dict(frames=index,over_33ms=over30,source_age_ms=summary['source_age_ms'])),flush=True)
        return summary
    except BaseException as error:
        write_json(a.output/'error.json',dict(error=repr(error)));raise
    finally:
        if light:cleanup('light_probe',light.close)
        if branch:cleanup('NPU',branch.close)
        if source_owner:cleanup('source',source_owner.close)
        if components:cleanup('native components',components.close)
        if screen:cleanup('screen',screen.close)
        if publisher:cleanup('publisher',publisher.close)
        for name,writer in [('trace',trace),('producer',producer),('preview',preview.spool if preview else None)]:
            if writer and not writer.closed:cleanup(name,writer.close)
        if scope:cleanup('runtime',scope.close)
        def gc_aliases():
            for role,name in [('producer','npu-runtime'),('consumer','main-runtime')]:
                path=a.output/(name+'.json')
                if path.exists():
                    value=json.loads(path.read_text());write_json(a.output/(role+'-gc.json'),dict(value.get('gc_events',{}),window=value.get('gc_window')))
        cleanup('GC evidence',gc_aliases)
        cleanup('affinity',lambda:os.sched_setaffinity(0,before_affinity))
        write_json(a.output/'cleanup.json',dict(errors=cleanup_errors,affinity_restored=sorted(os.sched_getaffinity(0))==sorted(before_affinity)))
        if cleanup_errors:
            if summary is not None:
                summary['completed']=False;summary['cleanup_errors']=cleanup_errors;write_json(a.output/'summary.json',summary)
            raise RuntimeError('Parallel App resource restoration failed: '+str(cleanup_errors))


def main(control_stop=None):run(parse_arguments(),control_stop)


if __name__=='__main__':main()
