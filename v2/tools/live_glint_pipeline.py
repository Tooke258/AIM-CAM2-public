"""Live CAM2 capture + current YOLO26 + C++ glint, fixed dual-core mailbox.

Read-return timestamps are not exposure timestamps. Camera frame/exposure IDs
are unavailable; read/CRC cadence cannot establish zero sensor-frame loss.
Preview samples are retained in RAM and written only after timed acquisition.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
from collections import Counter,deque
import json
import multiprocessing as mp
from pathlib import Path
import time
import cv2
import numpy as np
from benchmark_glint_native import stats
from benchmark_glint_pipeline import Postprocess, sha
from gc_timing_probe import GcTimingProbe
from nv21_roi_shared import Nv21RoiWriter
from reusable_yolo_input import ReusableYoloInput
from shared_stage_mailbox import SharedStageMailbox
from white_glint_native import NativeWhiteGlint
from yolo26_head_decode import HEAD_FLOATS, head_views, decode_heads
from nv21_front_native import Nv21Front, Nv21Glint
from borrowed_nv21 import BorrowedNv21
from ivps_front_native import IvpsFront
from tracking_runtime import compact_observation,prepare_collection,RuntimeMemory,CaptureGcWindow
from slot_preview import SlotPreview, diagnostic_crc
from camera_controls import configure_capture
from stage_profile import StageProfile
from light_schedule import LightThreadProbe,LightStageProbe,NiceScope,thread_inventory
from continuous_trace import JsonlWriter,PreviewWriter,ConsumerSummary,Histogram,Cadence,validate_streams
from glint_result_stream import ResultPublisher
from camera_light import get_light
from roi_screen_preview import RoiScreenPreview
from roi_geometry import DEFAULT_ROI,validate_roi,scene_for_roi,fit_rect


def cadence(stamps):
    intervals = np.diff(stamps)/1e6
    return dict(hz=(len(stamps)-1)*1e9/(stamps[-1]-stamps[0]), intervals_ms=stats(intervals.tolist()),
                gaps_ge_33_33_ms=int(np.sum(intervals >= 1000/30))) if len(stamps) > 1 else None


def driver_counters():
    result = {}
    for name in ['vin/statistics', 'ivps']:
        path = Path('/proc/ax_proc')/name
        if path.exists():
            result[name] = path.read_text()
    return result


def consumer(fixture, library, pixels, heads, mailbox, connection, output, preview_hz, front_library, precollect, compact_trace, preview_after_release=False, defer_preview=False, defer_cycle_gc=False, stage_profile=False, light_profile=False, consumer_nice=None,stream_output=False,freeze_cycle_gc=False):
    native = None
    trace_writer=preview_writer=publisher=screen_preview=None
    probe = GcTimingProbe(256 if stream_output else None)
    gc_window=CaptureGcWindow(defer_cycle_gc,freeze_cycle_gc)
    priority=NiceScope(consumer_nice);light=None
    try:
        os.sched_setaffinity(0, {1})
        cv2.setNumThreads(1)
        light=LightThreadProbe() if light_profile else None
        native = NativeWhiteGlint(library)
        _,_,roi_width,roi_height=fixture['crop_xywh']
        frontend = Nv21Front(front_library,roi_width,roi_height) if front_library else None
        diagnostic = StageProfile() if stage_profile else None
        post = Postprocess(fixture, Nv21Glint(frontend, native) if frontend else native, diagnostic)
        frames = np.frombuffer(pixels, np.uint8).reshape((2,roi_height*3//2,roi_width) if frontend else (2,roi_height,roi_width,3))
        frames.setflags(write=False)
        head_slots = np.frombuffer(heads, np.float32).reshape(2, HEAD_FLOATS)
        head_slots.setflags(write=False)
        head_view_slots = [head_views(h) for h in head_slots]
        output=Path(output)
        if fixture.get('screen_preview'):screen_preview=RoiScreenPreview(output/'roi-screen.bin',nv21=bool(frontend),roi=fixture['crop_xywh'],scene=fixture['scene_xyxy'])
        result_config=fixture.get('result_output',{})
        if result_config.get('enabled') or result_config.get('status_path'):
            publisher=ResultPublisher(result_config,result_config.get('status_path') or output/'result-status.json',
                dict(requested_fps=result_config.get('requested_fps'),model_sha256=result_config.get('model_sha256'),
                     exposure_us=result_config.get('exposure_us'),gain=result_config.get('gain'),initial_light=result_config.get('initial_light')))
        if stream_output:
            trace_writer=JsonlWriter(output/'observations.jsonl')
            preview_writer=PreviewWriter(output,frames.shape[1:])
        recorder = SlotPreview(frames.shape[1:], preview_hz, preview_after_release, defer_preview,preview_writer)
        rows, previews, preview_meta = deque(maxlen=128) if stream_output else [], recorder.previews, recorder.meta
        aggregate=ConsumerSummary() if stream_output else None
        total_rows=0
        memory=RuntimeMemory(max_samples=600 if stream_output else None)
        preview_bytes=0
        initial_collection=prepare_collection(precollect)
        memory.sample(0,force=True,label='ready')
        connection.send(dict(ready=True, pid=os.getpid(), affinity=sorted(os.sched_getaffinity(0)),initial_collection=initial_collection))
        cpu_begin = time.process_time_ns()
        priority.start()
        probe.start()
        gc_window.start()
        while True:
            claimed = mailbox.claim()
            if claimed is None:
                break
            lease, sample, timing = claimed
            if diagnostic: diagnostic.begin(sample['frame'])
            begin = time.monotonic_ns()
            if light:light.begin(begin)
            profile_begin = diagnostic.stamp(begin) if diagnostic else None
            raw = decode_heads(head_view_slots[lease.slot], conf_th=.2)
            objects = np.asarray([[o.x, o.y, o.w, o.h, o.score] for o in raw], np.float64).reshape(-1, 5)
            decoded = time.monotonic_ns()
            if diagnostic:
                profile_decoded = diagnostic.stamp(decoded)
                diagnostic.record('head_decode', profile_begin, profile_decoded)
            row = post(sample, frames[lease.slot], objects)
            done = time.monotonic_ns()
            light_row=light.finish(done) if light else None
            if diagnostic:
                profile_done = diagnostic.stamp(done)
                diagnostic.record('postprocess', profile_decoded, profile_done)
                diagnostic.record('compute_total', profile_begin, profile_done)
            row.update(timing, done_ns=done, queue_ms=(begin-timing['a_done_ns'])/1e6,
                       source_age_ms=(done-timing['source_due_ns'])/1e6,
                       b_total_ms=(done-begin)/1e6, b_decode_ms=(decoded-begin)/1e6,
                       transport_sequence=lease.sequence, slot_generation=lease.generation)
            if light:row['light_profile']=light_row
            screen_copy_begin=time.monotonic_ns() if screen_preview else None
            screen_sample=screen_preview.snapshot(frames[lease.slot],row) if screen_preview else None
            if screen_preview:row['screen_snapshot_ms']=(time.monotonic_ns()-screen_copy_begin)/1e6
            row.update(recorder.complete(frames[lease.slot], sample, frontend, lambda: mailbox.release(lease),force=bool(fixture.get('identity_audit') and row['gate_applied'])))
            row['slot_hold_after_result_ms'] = (row['slot_release_ns']-done)/1e6
            if screen_preview:screen_preview.submit(screen_sample)
            screen_sample=None
            if publisher:publisher.offer(row)
            if diagnostic:
                diagnostic.record('preview_snapshot_release', profile_done, diagnostic.stamp())
                row['stage_profile'] = diagnostic.finish()
            if compact_trace:
                compact_observation(row)
            rows.append(row)
            total_rows+=1
            if trace_writer:
                aggregate.add(row)
                trace_writer.submit(row)
            if len(previews)+len(recorder.pending)!=len(preview_meta):raise RuntimeError('Preview accounting mismatch')
            preview_bytes=recorder.retained_bytes
            memory.sample(len(rows),preview_bytes)
        cpu_ms = (time.process_time_ns()-cpu_begin)/1e6
        profile = probe.stop()
        scheduling=priority.finish()
        if screen_preview:screen_preview.close()
        result_summary=publisher.close() if publisher else None
        if result_summary is not None:
            (output/'result-output.json').write_text(json.dumps(result_summary,indent=2,allow_nan=False)+'\n')
        writer_info=trace_writer.close() if trace_writer else None
        preview_finalization=recorder.materialize(frontend) if stream_output else None
        memory.sample(len(rows),preview_bytes,force=True,label='capture_end')
        profile['window']=gc_window.finish()
        memory.sample(len(rows),preview_bytes,force=True,label='collector_restored')
        if not stream_output:preview_finalization=recorder.materialize(frontend)
        memory.sample(len(rows),recorder.retained_bytes,force=True,label='previews_materialized')
        output = Path(output)
        (output/'consumer-scheduling.json').write_text(json.dumps(scheduling,indent=2)+'\n')
        if diagnostic:
            (output/'consumer-environment.json').write_text(json.dumps(diagnostic.environment,indent=2)+'\n')
        if stream_output:
            preview_info=dict(streaming=True,raw_shape=list(frames.shape[1:]),encoding='NV21' if frontend else 'BGR888',sample_count=recorder.sample_count,requested_hz=preview_hz,finalization=preview_finalization)
            (output/'consumer-summary.json').write_text(json.dumps(aggregate.result(),indent=2)+'\n')
            (output/'consumer-writer.json').write_text(json.dumps(writer_info,indent=2)+'\n')
        else:
            with (output/'preview.bgr').open('wb') as file:
                for data in previews:file.write(data)
            preview_info=dict(size=[650,130],samples=preview_meta,requested_hz=preview_hz,finalization=preview_finalization)
        preview_info.update(source_crop_xywh=fixture['crop_xywh'],image_rect=fit_rect(roi_width,roi_height,650,130))
        (output/'preview.json').write_text(json.dumps(preview_info,indent=2)+'\n')
        (output/('observations-tail.json' if stream_output else 'observations.json')).write_text(json.dumps(list(rows), indent=2, allow_nan=False)+'\n')
        (output/'consumer-gc.json').write_text(json.dumps(profile, indent=2)+'\n')
        row_count,preview_count=total_rows,recorder.sample_count if stream_output else len(previews)
        rows.clear();previews.clear();preview_meta.clear()
        cleanup=prepare_collection(True)
        memory.sample(0,force=True,label='trace_released_after_gc')
        (output/'consumer-memory.json').write_text(json.dumps(dict(**memory.result(),cleanup=cleanup),indent=2)+'\n')
        connection.send(dict(completed=True, rows=row_count, cpu_ms=cpu_ms, previews=preview_count,result_output=result_summary))
    except BaseException as error:
        mailbox.stop()
        connection.send(dict(error=repr(error)))
    finally:
        if screen_preview and not screen_preview.closed:screen_preview.close()
        if publisher and not publisher.closed:publisher.close()
        probe.stop()
        priority.finish()
        if light:light.close()
        for writer in [trace_writer,preview_writer]:
            if writer and not writer.closed:writer.close()
        gc_window.finish(collect=False)
        if native:
            native.close()
        connection.close()


def argument_parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['output', 'library', 'npu-model']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--seconds', type=float, default=30.)
    p.add_argument('--fps', type=int, choices=(30,60), default=60, help='Requested camera channel rate; actual cadence is measured separately')
    p.add_argument('--preview-hz', type=float, default=10.)
    p.add_argument('--wait-start', action='store_true')
    p.add_argument('--front-library', type=Path, help='Explicit native NV21 fast path; default keeps the old BGR reference')
    p.add_argument('--camera-bgr', action='store_true', help='Opt-in single full-size hardware BGR channel; no cross-channel pairing')
    p.add_argument('--ivps-library', type=Path, help='Direct AX frame acquisition; requires native NV21 frontend')
    p.add_argument('--ivps-hardware', action='store_true', help='Create NN tile by synchronous same-frame VPP resize plus small C++ conversion')
    p.add_argument('--exposure-us', type=int, help='Optional controlled exposure, paired with --gain')
    p.add_argument('--exposure-override-us',type=int,choices=(2500,2750,3000),default=None,
                   help='Explicit parallel-baseline exposure override; absent keeps the frozen profile')
    p.add_argument('--gain', type=int, help='Optional controlled gain, paired with --exposure-us')
    p.add_argument('--precollect', action='store_true', help='Collect startup objects before timed acquisition; keep automatic GC enabled')
    p.add_argument('--compact-trace', action='store_true', help='Keep selected box and all outputs; omit verbose candidate/component audit graphs')
    p.add_argument('--preview-after-release', action='store_true', help='Snapshot sampled pixels, release slot, then convert/resize the owned preview')
    p.add_argument('--no-roi-crc', action='store_true', help='Skip diagnostic ROI CRC; does not change detector input or outputs')
    p.add_argument('--defer-preview', action='store_true', help='Keep owned sampled pixels in RAM; convert/resize only after timed capture')
    p.add_argument('--defer-cycle-gc', action='store_true', help='Pause automatic cycle scans only during finite acquisition; restore and collect after timing')
    p.add_argument('--stage-profile', action='store_true', help='Opt-in per-stage wall/thread CPU and per-frame scheduler/fault diagnostics')
    p.add_argument('--light-profile', action='store_true', help='Cached schedstat plus two thread CPU clocks per compute section')
    p.add_argument('--consumer-nice',type=int,choices=(-10,0),help='Ordinary consumer thread nice during finite capture; original value restored')
    p.add_argument('--producer-nice',type=int,choices=(-10,0),help='Opt-in producer main-thread nice, with boundary thread audit and restoration; helpers unchanged')
    p.add_argument('--capture-nice',type=int,choices=(-10,0),help='Parallel glint entry: opt-in CPU1 camera/glint main-thread nice; SDK and helper threads unchanged')
    p.add_argument('--result-nice',type=int,choices=(-10,0),help='Parallel glint socket-owner nice; defaults to capture-nice so output is not left below the capture thread')
    p.add_argument('--result-handoff-ms',type=float,default=0.,help='Parallel entry: requested local send handoff wait in 0..2 ms, not an ACK wait; default asynchronous')
    p.add_argument('--result-wakeup',choices=('event','socket'),default='event',help='Parallel entry: event polling baseline or combined socket/publication wait')
    p.add_argument('--result-timing-capacity',type=int,default=0,help='Parallel entry: opt-in sender stage samples, 0 disables (default), maximum 512')
    p.add_argument('--warmup-frames',type=int,default=0,help='Parallel entry: retained main-path warmup evidence before measured output, using a separate tracker')
    p.add_argument('--warmup-state',choices=('fresh','preserve'),default='fresh',help='Parallel entry: preserve genuine unexported warmup search history, with current-image detection still required')
    p.add_argument('--recovery-policy',choices=('full_search','direct_yolo'),default='full_search',help='Parallel research: direct_yolo skips synchronous broad recovery; typed coarse results are JSON-only, never AIMO v1 glints')
    p.add_argument('--direct-white-native',action='store_true',help='Parallel entry: exact native NV21 min(B,G,R) crop; requires updated frontend library')
    p.add_argument('--direct-component-library',type=Path,help='Parallel entry: native rectangular white-component library; requires --direct-white-native')
    p.add_argument('--batch-component-filter',action='store_true',help='Parallel entry: batch identical area/border gates only for searches with at least 64 components')
    p.add_argument('--expected-npu-model-sha256',help='Parallel research: explicit SHA256 pin for a separately validated candidate; default retains baseline pin')
    p.add_argument('--app-exit',action='store_true',help='Drain the current frame and finish normally when the Maix App exit flag is set')
    p.add_argument('--stream-output',action='store_true',help='Bounded background JSONL/raw-preview writers, fixed-size tails and online histogram summaries')
    p.add_argument('--freeze-cycle-gc',action='store_true',help='Freeze persistent startup objects, leave automatic GC enabled for new frame objects, unfreeze at exit')
    p.add_argument('--identity-audit',action='store_true',help='Streaming only: save multi-box evidence and exact event images in addition to periodic previews')
    p.add_argument('--legacy-glint-identity',action='store_true',help='Disable shared-component duplicate-box merging for comparison')
    p.add_argument('--result-output',action='store_true',help='Serve AIMO raw observations on the existing USB network')
    p.add_argument('--result-bind',default='10.6.100.1')
    p.add_argument('--result-port',type=int,default=18766)
    p.add_argument('--result-max-age-ms',type=float,default=100.)
    p.add_argument('--result-ack-timeout-ms',type=float,default=250.)
    p.add_argument('--result-status',type=Path,help='Low-rate status JSON for the touchscreen, even with transmission disabled')
    p.add_argument('--light',choices=('on','off','keep'),default='on',help='Initial body-light state; keep preserves the panel-owned setting')
    p.add_argument('--screen-preview',action='store_true',help='Latest-only 1 Hz ROI image for the touchscreen; independent of preview-hz')
    p.add_argument('--roi',nargs=4,type=int,default=list(DEFAULT_ROI),metavar=('X','Y','W','H'),help='Even-aligned software crop in 1920x1080 source pixels')
    return p


def parse_arguments(argv=None):
    p = argument_parser()
    return validate_arguments(p.parse_args(argv), p)


def validate_arguments(a, p):
    if a.direct_component_library and not a.direct_white_native:
        p.error('Native direct components require --direct-white-native')
    expected=getattr(a,'expected_npu_model_sha256',None)
    if expected is not None and (len(expected)!=64 or any(c not in '0123456789abcdef' for c in expected)):
        p.error('Expected lowercase 64-character model SHA256')
    roi_x,roi_y,roi_w,roi_h=validate_roi(a.roi)
    if not 0<=a.warmup_frames<=60:p.error('Warmup frames must be in 0..60')
    if not 0<=a.result_handoff_ms<=2:p.error('Result handoff budget must be in 0..2 ms')
    if not 0<=a.result_timing_capacity<=512:p.error('Result timing capacity must be in 0..512')
    import ipaddress
    ipaddress.IPv4Address(a.result_bind)
    if not 1024<=a.result_port<=65535 or not 10<=a.result_max_age_ms<=1000 or not 50<=a.result_ack_timeout_ms<=5000:
        p.error('Invalid result endpoint/timeouts')
    if a.defer_preview:a.preview_after_release=True
    if a.camera_bgr and a.front_library:
        raise ValueError('Select native NV21 or hardware BGR, not both')
    if (a.ivps_library and not a.front_library) or (a.ivps_hardware and not a.ivps_library):
        raise ValueError('Direct IVPS requires --front-library; hardware requires --ivps-library')
    if a.ivps_library and tuple(a.roi)!=DEFAULT_ROI:raise ValueError('The research IVPS bridge only supports its original fixed ROI')
    if a.stage_profile and a.ivps_library:
        raise ValueError('Stage CPU diagnostics currently require the SDK camera entry')
    if (a.result_output or a.result_status) and a.ivps_library:
        raise ValueError('AIMO mode 1 requires the SDK camera read-return timestamp entry')
    if a.light_profile and (a.stage_profile or a.ivps_library):raise ValueError('Light diagnostics require SDK entry and no detailed profiler')
    if a.freeze_cycle_gc and a.defer_cycle_gc:raise ValueError('Choose freeze or defer GC')
    if a.stream_output and (a.stage_profile or a.ivps_library or a.defer_preview):
        raise ValueError('Streaming requires SDK entry, no unbounded profilers or RAM-deferred previews')
    if a.stream_output and a.defer_cycle_gc:raise ValueError('Streaming must keep automatic GC enabled')
    if a.identity_audit and not a.stream_output:raise ValueError('Identity audit requires bounded streaming')
    if (a.exposure_us is None)!=(a.gain is None) or (a.exposure_us is not None and min(a.exposure_us,a.gain)<=0):
        raise ValueError('Positive exposure/gain must be supplied together')
    if a.output.exists() or not np.isfinite(a.seconds) or a.seconds < 0 or (a.seconds==0 and not (a.stream_output and a.app_exit)) or not 0 <= a.preview_hz <= 15:
        raise ValueError('New output and valid duration/preview rate required')
    return a


def main(control_stop=None):
    a = parse_arguments()
    roi_x,roi_y,roi_w,roi_h=validate_roi(a.roi)
    a.output.mkdir(parents=True)
    os.sched_setaffinity(0, {0})
    cv2.setNumThreads(1)
    fixture = dict(crop_xywh=list(a.roi), scene_xyxy=scene_for_roi(a.roi), diagnostics=True,
                   screen_preview=a.screen_preview,
                   merge_shared_glint=not a.legacy_glint_identity,identity_audit=a.identity_audit,
                   detector_config=dict(threshold=240, minimum_peak=245, inner_fraction=.42,
                       minimum_area=3, maximum_box_area_fraction=.15, close_kernel=1, competing_ratio=.8, competing_distance_px=3.))
    fixture['result_output']=dict(enabled=a.result_output,bind=a.result_bind,port=a.result_port,
        max_age_ms=a.result_max_age_ms,ack_timeout_ms=a.result_ack_timeout_ms,
        roi_xywh=list(a.roi),
        status_path=str(a.result_status.resolve()) if a.result_status else None,
        requested_fps=a.fps,exposure_us=a.exposure_us,gain=a.gain,model_sha256=sha(a.npu_model),initial_light=a.light)
    assert sha(a.npu_model) == '5dd7e2df38cf462e61c6c34b1809df6ce6e48956662517bf69c924dc10bd984c'
    context = mp.get_context('spawn')
    pixels = context.RawArray('B', 2*roi_h*roi_w*3 if not a.front_library else 2*(roi_h*3//2)*roi_w)
    frames = np.frombuffer(pixels, np.uint8).reshape((2,roi_h*3//2,roi_w) if a.front_library else (2,roi_h,roi_w,3))
    heads = context.RawArray('f', 2*HEAD_FLOATS)
    head_slots = np.frombuffer(heads, np.float32).reshape(2, HEAD_FLOATS)
    destination_heads = [head_views(h) for h in head_slots]
    mailbox = SharedStageMailbox(context)
    receive, send = context.Pipe(duplex=False)
    worker = context.Process(target=consumer, args=(fixture, str(a.library.resolve()), pixels, heads, mailbox, send, str(a.output), a.preview_hz, str(a.front_library.resolve()) if a.front_library else None, a.precollect,a.compact_trace,a.preview_after_release,a.defer_preview,a.defer_cycle_gc,a.stage_profile,a.light_profile,a.consumer_nice,a.stream_output,a.freeze_cycle_gc))
    worker.start()
    send.close()
    cam = lamp = reader = None
    probe = GcTimingProbe(256 if a.stream_output else None)
    gc_window=CaptureGcWindow(a.defer_cycle_gc,a.freeze_cycle_gc)
    diagnostic=StageProfile() if a.stage_profile else None
    light=None
    trace_writer=None
    producer_priority=NiceScope(a.producer_nice)
    producer_threads={}
    try:
        if not receive.poll(30):
            raise RuntimeError('Consumer startup timeout')
        worker_info = receive.recv()
        if not worker_info.get('ready'):
            raise RuntimeError(worker_info)
        from maix import app, camera, image, gpio, pinmap, err
        from maixcam2_yolo_raw import RawYOLO26
        lamp=get_light();pin=lamp.pin
        if a.light!='keep':lamp.value(a.light=='on')
        mud = a.output/'live.mud'
        mud.write_text('[basic]\ntype = axmodel\nmodel_npu = '+str(a.npu_model)+'\nmodel_vnpu = '+str(a.npu_model)+'\n\n[extra]\nmodel_type = yolo26\ntype = detector\ninput_type = rgb\nlabels = steel_ball\ninput_cache = true\noutput_cache = true\ninput_cache_flush = true\noutput_cache_inval = true\nmean = 0,0,0\nscale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n')
        detector = RawYOLO26(str(mud), integer_boxes=False)
        preparer = Nv21Front(a.front_library,roi_w,roi_h) if a.front_library else ReusableYoloInput(roi_w,roi_h)
        sdk_image = image.cv2image(preparer.rgb, bgr=False, copy=False)
        for _ in range(12):
            detector.detect(sdk_image, conf_th=.2, iou_th=.7)
        cam = camera.Camera(width=1920, height=1080, format=image.Format.FMT_BGR888 if a.camera_bgr else image.Format.FMT_YVU420SP, fps=a.fps, buff_num=2)
        cam.skip_frames(60)
        capture_controls=configure_capture(cam,a.fps,a.exposure_us,a.gain)
        writer = Nv21RoiWriter([1920, 1080], fixture['crop_xywh'])
        preflight = dict(enabled=bool(a.front_library), frames=0, raw_identical=True, rgb_identical=True, local_bgr_identical=True)
        if a.front_library:
            old_preparer = ReusableYoloInput(roi_w,roi_h)
            for _ in range(8):
                original = cam.read(block=True, block_ms=500)
                if original is None:
                    raise RuntimeError('Camera preflight timeout')
                borrowed = BorrowedNv21(original, image.image2cv)
                reference = np.frombuffer(original.to_bytes(copy=False), np.uint8).reshape(1620, 1920)
                np.testing.assert_array_equal(borrowed.raw, reference)
                band = writer.extract(borrowed.raw)
                bgr = cv2.cvtColor(band, cv2.COLOR_YUV2BGR_NV21)
                np.testing.assert_array_equal(preparer.prepare(band), old_preparer.prepare(bgr))
                np.testing.assert_array_equal(preparer.crop(band, 0, 0, roi_w, roi_h), bgr)
                preflight['frames'] += 1
            del original, borrowed, reference, band, bgr
        ivps_preflight = None
        if a.ivps_library:
            reader = IvpsFront(a.ivps_library)
            reader.rgb = preparer.rgb
            if a.ivps_hardware:
                ivps_preflight = reader.validate_hardware()
        config = dict(fixture=fixture, requested_fps=a.fps, fps_control='constructor_channel_rate', sdk_reported_fps=cam.fps(), camera_buff_num=cam.buff_num(),
                      source_size=[1920, 1080], encoding='BGR888' if a.camera_bgr else 'NV21', crop='software_BGR_ROI_copy' if a.camera_bgr else ('software_NV21_shared_then_local_BGR' if a.front_library else 'software_even_aligned_NV21_direct_to_shared_BGR'),
                      hardware_bgr=a.camera_bgr,
                      variable_roi=tuple(a.roi)!=DEFAULT_ROI,
                      light_pin=pin, light_readback=lamp.value(), exposure_us=cam.exposure(), gain=cam.gain(),
                      ae_mode=str(cam.exp_mode()), awb_mode=str(cam.awb_mode()),
                      ai_isp_config=app.get_sys_config_kv('npu','ai_isp','__MISSING__'),
                      ai_isp_workmode=cam.get_aiisp_workmode(),controlled_exposure=a.exposure_us is not None,
                      gc_precollect=a.precollect,compact_trace=a.compact_trace,
                      preview_after_release=a.preview_after_release,roi_crc_enabled=not a.no_roi_crc,
                      preview_deferred=a.defer_preview,
                      cycle_gc_deferred=a.defer_cycle_gc,
                      stage_profile=a.stage_profile,
                      light_profile=a.light_profile,consumer_nice=a.consumer_nice,producer_nice=a.producer_nice,
                      app_exit_enabled=a.app_exit,
                      stream_output=a.stream_output,startup_gc_frozen=a.freeze_cycle_gc,
                      identity_audit=a.identity_audit,merge_shared_glint=not a.legacy_glint_identity,
                      timestamp_reference='AX_IVPS_GetChnFrame return, not exposure' if reader else 'camera.read return, not exposure', sensor_frame_ids_available=False,
                      ivps_frame_ids_available=bool(reader),
                      ivps_hardware=a.ivps_hardware, ivps_library_sha256=sha(a.ivps_library) if reader else None,
                      ivps_hardware_preflight=ivps_preflight,
                      payload_encoding='NV21' if a.front_library else 'BGR888', native_frontend_preflight=preflight,
                      front_library_sha256=sha(a.front_library) if a.front_library else None,
                      nn_preprocessing=getattr(preparer,'backend','opencv_bgr'),capture_controls=capture_controls,
                      preview_hz=a.preview_hz, library_sha256=sha(a.library), npu_model_sha256=sha(a.npu_model),
                      producer_affinity=sorted(os.sched_getaffinity(0)), consumer=worker_info)
        (a.output/'ready.json').write_text(json.dumps(config, indent=2)+'\n')
        print('READY', str(a.output), flush=True)
        if a.wait_start:
            deadline = time.monotonic()+180
            while not (a.output/'START').exists():
                if not worker.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError('Start gate timeout or consumer failure')
                time.sleep(.1)
        # Drain startup/wait-gate buffering without relying on unsupported clear_buff.
        cam.skip_frames(8)
        before = driver_counters()
        producer_rows = deque(maxlen=128) if a.stream_output else []
        producer_metrics={k:Histogram() for k in ['frame_to_shared_ms','frame_access_ms','roi_convert_ms','rgb_input_ms']} if a.stream_output else None
        source_cadence=Cadence() if a.stream_output else None
        if a.stream_output:trace_writer=JsonlWriter(a.output/'producer.jsonl')
        light=LightStageProbe() if a.light_profile else None
        initial_collection=prepare_collection(a.precollect)
        memory=RuntimeMemory(max_samples=600 if a.stream_output else None);memory.sample(0,force=True,label='ready')
        (a.output/'producer-precollect.json').write_text(json.dumps(initial_collection,indent=2)+'\n')
        if a.producer_nice is not None:producer_threads['before']=thread_inventory()
        producer_priority.start()
        if a.producer_nice is not None:producer_threads['during']=thread_inventory()
        gc_window.start()
        epoch = time.monotonic_ns()
        deadline = epoch+round(a.seconds*1e9) if a.seconds else None
        cpu_begin = time.process_time_ns()
        probe.start()
        index = 0
        stop_reason = 'duration'
        while deadline is None or time.monotonic_ns() < deadline:
            if diagnostic: diagnostic.begin(index)
            wait = time.monotonic_ns()
            profile_wait = diagnostic.stamp(wait) if diagnostic else None
            while True:
                if not worker.is_alive():
                    raise RuntimeError('Consumer exited')
                try:
                    lease = mailbox.acquire_write(index, timeout=.1)
                    break
                except TimeoutError:
                    continue
            acquired = time.monotonic_ns()
            if diagnostic:
                profile_acquired = diagnostic.stamp(acquired)
                diagnostic.record('slot_wait', profile_wait, profile_acquired)
            source_meta = None
            if reader:
                source_meta = reader.read(frames[lease.slot], a.ivps_hardware)
                source = source_meta['acquired_ns']
                accessed = converted = time.monotonic_ns()
            else:
                frame = cam.read(block=True, block_ms=500)
                source = time.monotonic_ns()
                if light:light.begin(source)
                if diagnostic:
                    profile_source = diagnostic.stamp(source)
                    diagnostic.record('camera_read', profile_acquired, profile_source)
                if frame is None or (frame.width(), frame.height()) != (1920, 1080):
                    raise RuntimeError('Camera timeout or mode change')
                borrowed = BorrowedNv21(frame, image.image2cv) if a.front_library else None
                raw = image.image2cv(frame, ensure_bgr=False, copy=False) if a.camera_bgr else (borrowed.raw if borrowed is not None else np.frombuffer(frame.to_bytes(copy=False), np.uint8).reshape(1620, 1920))
                accessed = time.monotonic_ns()
                if light:light.mark('frame_access',accessed)
                if diagnostic:
                    profile_accessed = diagnostic.stamp(accessed)
                    diagnostic.record('frame_access', profile_source, profile_accessed)
                if a.camera_bgr:
                    if raw.dtype != np.uint8 or raw.shape != (1080, 1920, 3) or not raw.flags.c_contiguous:
                        raise RuntimeError('Hardware BGR layout changed')
                    np.copyto(frames[lease.slot], raw[roi_y:roi_y+roi_h,roi_x:roi_x+roi_w])
                elif a.front_library:
                    writer.extract(raw, frames[lease.slot])
                else:
                    writer.write(raw, frames[lease.slot])
                converted = time.monotonic_ns()
                if light:light.mark('roi_copy',converted)
                if diagnostic:
                    profile_converted = diagnostic.stamp(converted)
                    diagnostic.record('roi_copy', profile_accessed, profile_converted)
                del raw, borrowed, frame
            crc = diagnostic_crc(frames[lease.slot] if a.front_library or a.camera_bgr else writer.band, not a.no_roi_crc)
            checked = time.monotonic_ns()
            if light:light.mark('frame_release_crc',checked)
            if diagnostic:
                profile_checked = diagnostic.stamp(checked)
                diagnostic.record('frame_release_crc', profile_converted, profile_checked)
            if not a.ivps_hardware:
                preparer.prepare(frames[lease.slot])
            prepared = time.monotonic_ns()
            if light:light.mark('rgb_input',prepared)
            if diagnostic:
                profile_prepared = diagnostic.stamp(prepared)
                diagnostic.record('rgb_input', profile_checked, profile_prepared)
            outputs = detector.net.forward_image(sdk_image, mean=[0., 0., 0.], scale=[1/255]*3, copy_result=True)
            forwarded = time.monotonic_ns()
            if light:light.mark('npu_forward',forwarded)
            if diagnostic:
                profile_forwarded = diagnostic.stamp(forwarded)
                diagnostic.record('npu_forward', profile_prepared, profile_forwarded)
            for stride, (dst_b, dst_c) in zip((8, 16, 32), destination_heads[lease.slot]):
                src_b, src_c = detector.head(outputs, stride)
                np.copyto(dst_b, src_b)
                np.copyto(dst_c, src_c)
            detector.checked_shapes = True
            done = time.monotonic_ns()
            light_row=light.finish(done) if light else None
            if diagnostic:
                profile_done = diagnostic.stamp(done)
                diagnostic.record('head_copy', profile_forwarded, profile_done)
                diagnostic.record('compute_after_read', profile_source, profile_done)
            sample = dict(frame=index, pts=source, time_base=[1, 1000000000], time_s=source/1e9)
            mailbox.publish(lease, sample, [source, source, converted, prepared, done, source],
                            (forwarded-prepared)/1e6, (done-forwarded)/1e6)
            if diagnostic:
                diagnostic.record('publish', profile_done, diagnostic.stamp())
                profile_row=diagnostic.finish()
            producer_rows.append(dict(frame=index, source_ns=source, read_call_ms=(source-acquired)/1e6,
                                      slot_wait_ms=(acquired-wait)/1e6, frame_to_shared_ms=(converted-source)/1e6,
                                      frame_access_ms=(accessed-source)/1e6, roi_convert_ms=(converted-accessed)/1e6,
                                      crc_ms=(checked-converted)/1e6, rgb_input_ms=(prepared-checked)/1e6,
                                      crc32_nv21_roi=crc, source_to_a_done_ms=(done-source)/1e6, ivps=source_meta))
            if diagnostic: producer_rows[-1]['stage_profile']=profile_row
            if light:producer_rows[-1]['light_profile']=light_row
            if trace_writer:
                trace_writer.submit(producer_rows[-1])
                source_cadence.add(source)
                for key,metric in producer_metrics.items():metric.add(producer_rows[-1][key])
            index += 1
            memory.sample(len(producer_rows))
            if control_stop is not None and control_stop.is_set():
                stop_reason='user_stop'
                break
            if a.app_exit and app.need_exit():
                stop_reason = 'app_exit'
                break
        acquisition_end = time.monotonic_ns()
        while True:
            if not worker.is_alive():
                raise RuntimeError('Consumer exited before EOS')
            try:
                mailbox.finish(timeout=.1)
                break
            except TimeoutError:
                continue
        cpu_ms = (time.process_time_ns()-cpu_begin)/1e6
        gc_profile = probe.stop()
        producer_scheduling=producer_priority.finish()
        if a.producer_nice is not None:producer_threads['after']=thread_inventory()
        (a.output/'producer-scheduling.json').write_text(json.dumps(dict(**producer_scheduling,thread_audit=producer_threads),indent=2)+'\n')
        memory.sample(len(producer_rows),force=True,label='capture_end')
        gc_profile['window']=gc_window.finish()
        memory.sample(len(producer_rows),force=True,label='collector_restored')
        after = driver_counters()
        if reader:
            reader.close()
            reader = None
        cam.close()
        cam = None
        if trace_writer:
            (a.output/'producer-writer.json').write_text(json.dumps(trace_writer.close(),indent=2)+'\n')
        # Keep the latest manual choice; do not overwrite it with startup state.
        if not receive.poll(30):
            raise RuntimeError('Missing consumer completion')
        completed = receive.recv()
        if not completed.get('completed'):
            raise RuntimeError(completed)
        worker.join(5)
        if worker.is_alive() or worker.exitcode != 0:
            raise RuntimeError('Consumer failed to exit')
        rows = [] if a.stream_output else json.loads((a.output/'observations.json').read_text())
        if a.ivps_library:
            for row, producer in zip(rows, producer_rows):
                row.update(source_sequence=producer['ivps']['sequence'], driver_pts=producer['ivps']['driver_pts'])
            sequences = [r['source_sequence'] for r in rows]
            if any(b <= c for c,b in zip(sequences,sequences[1:])):
                raise RuntimeError('Repeated or out-of-order AX frame sequence')
            (a.output/'observations.json').write_text(json.dumps(rows, indent=2, allow_nan=False)+'\n')
        if a.stream_output:
            assert validate_streams(a.output)==index==completed['rows']
        else:
            assert len(rows) == len(producer_rows) == completed['rows']
            assert all(r['frame'] == i and r['transport_sequence'] == i and r['slot_generation'] == i//2+1 for i, r in enumerate(rows))
        if a.stream_output:
            summary=json.loads((a.output/'consumer-summary.json').read_text())
            summary.update(config=config,completed=True,requested_seconds=a.seconds,acquisition_seconds=(acquisition_end-epoch)/1e9,
                           stop_reason=stop_reason,read_cadence=source_cadence.result(),
                           **{k:m.result() for k,m in producer_metrics.items()},
                           application_discarded_reads=0,unique_exposure_frames_verified=False,sensor_frame_drops_verified=False,
                           producer_cpu_ms=cpu_ms,consumer_cpu_ms=completed['cpu_ms'],previews=completed['previews'],
                           light_final_readback=lamp.value(),driver_before=before,driver_after=after,
                           quantiles_approximate=True)
        else:
            summary = dict(config=config, completed=True, requested_seconds=a.seconds, acquisition_seconds=(acquisition_end-epoch)/1e9,
                       stop_reason=stop_reason,
                       frames=len(rows), read_cadence=cadence([r['source_ns'] for r in producer_rows]),
                       output_cadence=cadence([r['done_ns'] for r in rows]),
                       sources=dict(Counter(r['reason'] for r in rows)), states=dict(Counter(r['state'] for r in rows)),
                       current_coarse_frames=sum(r['coarse_center'] is not None for r in rows), raw_glint_frames=sum(r['raw_glint_center'] is not None for r in rows),
                       source_age_ms=stats([r['source_age_ms'] for r in rows]), b_total_ms=stats([r['b_total_ms'] for r in rows]),
                       npu_forward_ms=stats([r['npu_forward_ms'] for r in rows]), preview_copy_ms=stats([r['preview_copy_ms'] for r in rows]),
                       frame_to_shared_ms=stats([r['frame_to_shared_ms'] for r in producer_rows]),
                       frame_access_ms=stats([r['frame_access_ms'] for r in producer_rows]),
                       roi_convert_ms=stats([r['roi_convert_ms'] for r in producer_rows]),
                       rgb_input_ms=stats([r['rgb_input_ms'] for r in producer_rows]),
                       consecutive_equal_roi_crc=None if a.no_roi_crc else sum(b['crc32_nv21_roi'] == c['crc32_nv21_roi'] for b, c in zip(producer_rows, producer_rows[1:])),
                       unique_exposure_frames_verified=False, sensor_frame_drops_verified=False, application_discarded_reads=0,
                       producer_cpu_ms=cpu_ms, consumer_cpu_ms=completed['cpu_ms'], previews=completed['previews'],
                       source_sequence_gap_count=sum(b-c-1 for c,b in zip(sequences,sequences[1:])) if a.ivps_library else None,
                       light_final_readback=lamp.value(), driver_before=before, driver_after=after)
        if completed.get('result_output') is not None:summary['result_output']=completed['result_output']
        (a.output/('producer-tail.json' if a.stream_output else 'producer.json')).write_text(json.dumps(list(producer_rows), indent=2)+'\n')
        (a.output/'producer-gc.json').write_text(json.dumps(gc_profile, indent=2)+'\n')
        (a.output/'producer-memory.json').write_text(json.dumps(memory.result(),indent=2)+'\n')
        if diagnostic:
            (a.output/'producer-environment.json').write_text(json.dumps(diagnostic.environment,indent=2)+'\n')
        (a.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
        print('COMPLETED', json.dumps({k: summary[k] for k in ['frames', 'read_cadence', 'raw_glint_frames', 'source_age_ms']}), flush=True)
    except BaseException as error:
        (a.output/'error.json').write_text(json.dumps(dict(error=repr(error)))+'\n')
        raise
    finally:
        probe.stop()
        if light:light.close()
        producer_priority.finish()
        if trace_writer and not trace_writer.closed:trace_writer.close()
        gc_window.finish(collect=False)
        mailbox.stop()
        if reader is not None:
            reader.close()
        if cam is not None:
            cam.close()
        # The App and pipeline share the same process-lifetime light owner.
        if worker.is_alive():
            worker.terminate()
            worker.join(5)
        receive.close()


if __name__ == '__main__':
    main()
