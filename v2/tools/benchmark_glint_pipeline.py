"""Actual same-frame NPU -> association -> glint, serial and bounded dual-core.

Saved 1300x260 BGR crops simulate a hardware crop. Decode/preload/model startup,
camera, display, network, ray mapping and physical position are excluded.
Preparation, RGB SDK wrapping, NPU forward/decode, NMS, fixed scene gate,
optional multi-proposal glint gate, sequential TargetLock and raw glint are timed.
No frozen detector box, prediction or old calibration fills a measurement.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import copy
import gc
import hashlib
import json
import multiprocessing as mp
import platform
import queue
import threading
import time
import zlib
from pathlib import Path
import cv2
import numpy as np
from glint_candidate_gate import disambiguate_glint
from target_lock import TargetLock
from white_glint import GlintConfig, detect_white_glint
from white_glint_native import NativeWhiteGlint
from benchmark_glint_native import stats
from yolo26_head_decode import HEAD_FLOATS, head_views, decode_heads
from reusable_yolo_input import ReusableYoloInput, copy_owned_heads
from gc_timing_probe import GcTimingProbe
from shared_stage_mailbox import SharedStageMailbox
from owned_frame_copy import OwnedFrameCopy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def processing_span_ms(rows):
    if not rows or any(r['done_ns'] < r['offer_ns'] for r in rows):
        raise ValueError('Invalid processing timestamps')
    if any(b['done_ns'] <= a['done_ns'] for a, b in zip(rows, rows[1:])):
        raise ValueError('Completions must retain source order')
    span = (rows[-1]['done_ns']-rows[0]['offer_ns'])/1e6
    if span <= 0:
        raise ValueError('Empty processing span')
    return span


class Postprocess:
    def __init__(self, fixture, detector, profiler=None):
        self.tracker = TargetLock()
        self.fixture = fixture
        self.detector = detector
        self.config = GlintConfig(**fixture['detector_config'])
        self.profiler = profiler

    def __call__(self, sample, frame, objects):
        start = time.perf_counter_ns()
        prof = self.profiler
        profile_start = prof.stamp() if prof else None
        x, y, w, h = self.fixture['crop_xywh']
        scale = 320/max(w, h)
        rw,rh=round(w*scale),round(h*scale)
        px,py=(320-rw)//2,(320-rh)//2
        sx,sy=rw/w,rh/h
        offset = np.array([x, y], float)
        scene = self.fixture['scene_xyxy']
        candidates = []
        if len(objects):
            ids = np.asarray(cv2.dnn.NMSBoxes(objects[:, :4].tolist(), objects[:, 4].tolist(), .2, .7)).ravel()
            for j in ids:
                bx, by, bw, bh, score = objects[int(j)]
                # Restore source full-image coordinates before all identity gates.
                box = [(bx-px)/sx+x, (by-py)/sy+y, (bx+bw-px)/sx+x, (by+bh-py)/sy+y]
                center = ((np.asarray(box[:2])+box[2:])/2).tolist()
                if scene[0] <= center[0] < scene[2] and scene[1] <= center[1] < scene[3]:
                    candidates.append(dict(box=box, center=center, confidence=float(score)))
        nms_done = time.perf_counter_ns()
        if prof:
            profile_nms = prof.stamp()
            prof.record('post_nms_scene', profile_start, profile_nms)
        calls = 0
        inner_ms = 0.

        def glint(im, coarse, config):
            nonlocal calls, inner_ms
            profile_glint = prof.stamp() if prof else None
            local = dict(box=(np.asarray(coarse['box'])-np.tile(offset, 2)).tolist()) if coarse is not None else None
            result = self.detector(im, local, config)
            calls += 1
            if local is not None and hasattr(self.detector, 'last_native_ms'):
                inner_ms += self.detector.last_native_ms
            # Own returned metadata; do not mutate detector-owned input/proposals.
            for candidate in result['candidates']:
                candidate['center'] = (np.asarray(candidate['center'])+offset).tolist()
                candidate['box'] = (np.asarray(candidate['box'])+np.tile(offset, 2)).astype(int).tolist()
            if result['center'] is not None:
                result['center'] = result['selected']['center']
            if prof: prof.record('glint_call', profile_glint, prof.stamp())
            return result

        eligible, gate, probes = disambiguate_glint(frame, candidates, self.config, detector=glint,merge_shared=self.fixture.get('merge_shared_glint',True))
        shadow=None
        if self.fixture.get('identity_audit') and gate.get('duplicate_boxes_removed',0):
            shadow=copy.deepcopy(self.tracker).step(sample['time_s'],candidates,geometry_known=True)
        if prof:
            profile_gate = prof.stamp()
            prof.record('post_gate_including_glint', profile_nms, profile_gate)
        lock = self.tracker.step(sample['time_s'], eligible, geometry_known=True)
        chosen = None
        if lock['current_target_observed']:
            chosen = min(eligible, key=lambda c: float(np.linalg.norm(np.asarray(c['center'])-lock['coarse_center'])))
        cached = next((g for c, g in probes if c is chosen), None)
        if prof:
            profile_lock = prof.stamp()
            prof.record('post_lock_select', profile_gate, profile_lock)
        result = cached if cached is not None else glint(frame, chosen, self.config)
        if prof: prof.record('post_selected_glint', profile_lock, prof.stamp())
        end = time.perf_counter_ns()
        row = dict(frame=sample['frame'], time_s=sample['time_s'], pts=sample['pts'], time_base=sample['time_base'],
                    npu_signature=zlib.crc32(objects.astype(np.float32).tobytes()), npu_candidates=len(objects),
                    scene_candidates=len(candidates), gate_applied=gate['applied'], state=lock['state'],
                    glint_gate_reason=gate['reason'],duplicate_glint_boxes=gate.get('duplicate_boxes_removed',0),
                    lock_reason=lock['reason'], coarse_center=lock['coarse_center'], raw_glint_center=result['center'],
                    reason=result['reason'], glint_calls=calls, native_inner_ms=inner_ms,
                    nms_scene_ms=(nms_done-start)/1e6, post_ms=(end-start)/1e6,
                    measurement_valid=False, angle_valid=False, prediction_used=False)
        if self.fixture.get('diagnostics'):
            row.update(chosen_coarse=chosen, candidates=candidates, glint=result)
        if self.fixture.get('identity_audit') and gate['applied']:
            row['identity_evidence']=dict(gate=gate,same_prior_legacy_lock=shadow)
        return row


def run_mode(mode, inputs, fixture, detector, native, cpu_a, cpu_b):
    """One NPU owner; one state owner. At most two immutable frame jobs in flight."""
    from maix import image
    os.sched_setaffinity(0, {cpu_a})
    post = Postprocess(fixture, detect_white_glint if mode == 'python_serial' else native)
    rows = []
    worker_info = dict(a=dict(tid=threading.get_native_id(), affinity=sorted(os.sched_getaffinity(0))))
    failures = []
    stop = threading.Event()
    jobs = queue.Queue(maxsize=1)
    permits = threading.BoundedSemaphore(2)
    cpu_ns = dict(a=0, b=0)

    def consume(job):
        sample, frame, objects, timing = job
        begin = time.perf_counter_ns()
        cpu_begin = time.thread_time_ns()
        row = post(sample, frame, objects)
        done = time.perf_counter_ns()
        cpu_ns['b'] += time.thread_time_ns()-cpu_begin
        row.update(timing, queue_ms=(begin-timing['a_done_ns'])/1e6,
                   age_ms=(done-timing['offer_ns'])/1e6, done_ns=done)
        rows.append(row)

    def consumer():
        try:
            os.sched_setaffinity(0, {cpu_b})
            worker_info['b'] = dict(tid=threading.get_native_id(), affinity=sorted(os.sched_getaffinity(0)))
            while not stop.is_set():
                try:
                    job = jobs.get(timeout=.1)
                except queue.Empty:
                    continue
                if job is None:
                    return
                try:
                    consume(job)
                finally:
                    permits.release()
        except BaseException as error:
            failures.append(repr(error))
            stop.set()

    dual = mode == 'native_dual'
    thread = threading.Thread(target=consumer, name='glint-core-b') if dual else None
    if thread:
        thread.start()
    wall_begin = time.perf_counter_ns()
    process_begin = time.process_time_ns()
    try:
        for sample, frame in inputs:
            wait_start = time.perf_counter_ns()
            if dual:
                while not permits.acquire(timeout=.1):
                    if stop.is_set():
                        raise RuntimeError(failures)
            if stop.is_set():
                raise RuntimeError(failures)
            offer = time.perf_counter_ns()
            cpu_begin = time.thread_time_ns()
            tile = np.full((320, 320, 3), 114, np.uint8)
            tile[128:192] = cv2.resize(frame, (320, 64))
            rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
            # Borrowing is safe: rgb stays alive until detect() completes.
            sdk_image = image.cv2image(rgb, bgr=False, copy=False)
            prep_done = time.perf_counter_ns()
            raw = detector.detect(sdk_image, conf_th=.2, iou_th=.7)
            objects = np.asarray([[o.x, o.y, o.w, o.h, o.score] for o in raw], dtype=np.float64).reshape(-1, 5)
            objects.setflags(write=False)
            a_done = time.perf_counter_ns()
            cpu_ns['a'] += time.thread_time_ns()-cpu_begin
            timing = dict(offer_ns=offer, a_done_ns=a_done, backpressure_ms=(offer-wait_start)/1e6,
                          prep_ms=(prep_done-offer)/1e6, npu_forward_ms=detector.last_forward_ms,
                          npu_decode_ms=detector.last_decode_ms, a_ms=(a_done-offer)/1e6)
            job = (sample, frame, objects, timing)
            if dual:
                while True:
                    try:
                        jobs.put(job, timeout=.1)
                        break
                    except queue.Full:
                        if stop.is_set():
                            raise RuntimeError(failures)
            else:
                consume(job)
        if dual:
            while True:
                try:
                    jobs.put(None, timeout=.1)
                    break
                except queue.Full:
                    if stop.is_set():
                        raise RuntimeError(failures)
            thread.join(timeout=30)
            if thread.is_alive() or failures:
                raise RuntimeError(failures or 'consumer timeout')
    finally:
        stop.set()
        if thread:
            thread.join(timeout=2)
    harness_elapsed_ms = (time.perf_counter_ns()-wall_begin)/1e6
    wall_ms = processing_span_ms(rows)
    process_ms = (time.process_time_ns()-process_begin)/1e6
    assert [r['frame'] for r in rows] == [s['frame'] for s, _ in inputs]
    intervals = [(b['done_ns']-a['done_ns'])/1e6 for a, b in zip(rows, rows[1:])]
    metrics = ['prep_ms', 'npu_forward_ms', 'npu_decode_ms', 'a_ms', 'nms_scene_ms',
               'post_ms', 'native_inner_ms', 'queue_ms', 'age_ms', 'backpressure_ms']
    return dict(mode=mode, rows=rows, worker_info=worker_info, wall_ms=wall_ms,
                throughput_hz=len(rows)*1000/wall_ms, process_cpu_ms=process_ms, harness_elapsed_ms=harness_elapsed_ms,
                worker_thread_cpu_ms={k: v/1e6 for k, v in cpu_ns.items()}, dropped=0,
                summary={k: stats([r[k] for r in rows]) for k in metrics},
                completion_interval_ms=stats(intervals))


def process_consumer(fixture, library, pixels, heads, jobs, free_slots, stopping, connection, cpu_b, split, tuning, mailbox):
    """Spawned before accepting jobs: no SDK/NPU object crosses the boundary."""
    try:
        os.sched_setaffinity(0, {cpu_b})
        cv2.setNumThreads(1)
        native = NativeWhiteGlint(library, address_arguments=tuning.get('address_arguments', True))
        post = Postprocess(fixture, native)
        frames = np.frombuffer(pixels, np.uint8).reshape(2, 260, 1300, 3)
        frames.setflags(write=False)
        head_slots = np.frombuffer(heads, np.float32).reshape(2, HEAD_FLOATS)
        head_slots.setflags(write=False)
        probe = GcTimingProbe()
        if tuning.get('collect_before'):
            gc.collect()
        if tuning.get('gc_profile'):
            probe.start()
        connection.send(dict(ready=True, pid=os.getpid(), tid=threading.get_native_id(),
                             affinity=sorted(os.sched_getaffinity(0))))
        rows = []
        cpu_begin = time.process_time_ns()
        while not stopping.is_set():
            lease = None
            if mailbox is not None:
                claimed = mailbox.claim()
                if claimed is None:
                    break
                lease, sample, timing = claimed
                slot, objects = lease.slot, None
            else:
                try:
                    job = jobs.get(timeout=.1)
                except queue.Empty:
                    continue
                if job is None:
                    break
                sample, slot, objects, timing = job
            begin = time.perf_counter_ns()
            decode_ms = 0.
            if split:
                raw = decode_heads(head_views(head_slots[slot]), conf_th=.2)
                objects = np.asarray([[o.x, o.y, o.w, o.h, o.score] for o in raw], dtype=np.float64).reshape(-1, 5)
                decode_ms = (time.perf_counter_ns()-begin)/1e6
            row = post(sample, frames[slot], objects)
            done = time.perf_counter_ns()
            row['post_glint_ms'] = row['post_ms']
            row['post_ms'] = (done-begin)/1e6
            row.update(timing, queue_ms=(begin-timing['a_done_ns'])/1e6,
                       age_ms=(done-timing['offer_ns'])/1e6, done_ns=done, b_decode_ms=decode_ms)
            row['npu_decode_ms'] += decode_ms
            if timing.get('source_due_ns') is not None:
                row['source_age_ms'] = (done-timing['source_due_ns'])/1e6
            rows.append(row)
            # Release only after all pixel reads and output copies have ended.
            if mailbox is not None:
                row.update(transport_sequence=lease.sequence, slot_generation=lease.generation)
                mailbox.release(lease)
            else:
                free_slots.put(slot)
        cpu_ms = (time.process_time_ns()-cpu_begin)/1e6
        native.close()
        connection.send(dict(rows=rows, cpu_ms=cpu_ms, gc_profile=probe.stop()))
    except BaseException as error:
        stopping.set()
        connection.send(dict(error=repr(error)))
    finally:
        connection.close()


def run_process(inputs, fixture, detector, library, cpu_a, cpu_b, split=False, source_hz=0., tuning=None):
    from maix import image, tensor
    # The verified split path owns one reusable RGB/SDK input. Legacy timing
    # profiles explicitly set reuse_input=False to preserve their old workload.
    tuning = dict(reuse_input=bool(split), address_arguments=True,
                  transport='mailbox' if split else 'queue') | dict(tuning or {})
    transport = tuning.get('transport', 'queue')
    if transport not in ('queue', 'mailbox') or transport == 'mailbox' and not split:
        raise ValueError('Mailbox transport requires split decode')
    if tuning.get('copy_method', 'numpy') not in ('numpy', 'memmove'):
        raise ValueError('Unsupported shared image copy method')
    if tuning.get('borrow_heads') and not split:
        raise ValueError('Borrowed head transfer requires split decode')
    os.sched_setaffinity(0, {cpu_a})
    context = mp.get_context('spawn')
    pixels = context.RawArray('B', 2*260*1300*3)
    frames = np.frombuffer(pixels, np.uint8).reshape(2, 260, 1300, 3)
    copier = OwnedFrameCopy([frame for _, frame in inputs], frames) if tuning.get('copy_method') == 'memmove' else None
    heads = context.RawArray('f', 2*HEAD_FLOATS)
    head_slots = np.frombuffer(heads, np.float32).reshape(2, HEAD_FLOATS)
    mailbox = SharedStageMailbox(context) if transport == 'mailbox' else None
    jobs = None if mailbox is not None else context.Queue(maxsize=1)
    free_slots = None if mailbox is not None else context.Queue(maxsize=2)
    if free_slots is not None:
        for slot in range(2):
            free_slots.put(slot)
    stopping = mailbox.stopped if mailbox is not None else context.Event()
    receive, send = context.Pipe(duplex=False)
    process = context.Process(target=process_consumer, name='glint-core-b-process',
                              args=(fixture, str(library.resolve()), pixels, heads, jobs, free_slots, stopping, send, cpu_b, split, tuning, mailbox))
    process.start()
    send.close()
    if not receive.poll(30):
        process.terminate()
        process.join(5)
        raise RuntimeError('postprocess startup timeout')
    worker_b = receive.recv()
    if not worker_b.get('ready'):
        process.join(5)
        raise RuntimeError(worker_b)
    reuser = ReusableYoloInput(1300, 260) if tuning.get('reuse_input') else None
    shared_sdk_image = image.cv2image(reuser.rgb, bgr=False, copy=False) if reuser else None
    destination_views = [head_views(head_slots[slot]) for slot in range(2)]
    probe = GcTimingProbe()
    if tuning.get('collect_before'):
        gc.collect()
    if tuning.get('gc_profile'):
        probe.start()
    worker_a = dict(pid=os.getpid(), tid=threading.get_native_id(), affinity=sorted(os.sched_getaffinity(0)))
    wall_begin = time.perf_counter_ns()
    cpu_begin = time.process_time_ns()
    try:
        for index, (sample, frame) in enumerate(inputs):
            due = wall_begin + round(index*1e9/source_hz) if source_hz else None
            if due is not None:
                remaining = (due-time.perf_counter_ns())/1e9
                if remaining > 0:
                    time.sleep(remaining)
            wait_start = time.perf_counter_ns()
            while True:
                if stopping.is_set() or not process.is_alive():
                    raise RuntimeError('postprocess worker failed')
                try:
                    if mailbox is not None:
                        lease = mailbox.acquire_write(sample['frame'], timeout=.1)
                        slot = lease.slot
                    else:
                        slot = free_slots.get(timeout=.1)
                    break
                except (queue.Empty, TimeoutError):
                    continue
            offer = time.perf_counter_ns()
            if copier is not None:
                copier.copy(index, slot)
            else:
                np.copyto(frames[slot], frame)
            copied = time.perf_counter_ns()
            if reuser:
                rgb = reuser.prepare(frames[slot])
                sdk_image = shared_sdk_image
            else:
                tile = np.full((320, 320, 3), 114, np.uint8)
                tile[128:192] = cv2.resize(frames[slot], (320, 64))
                rgb = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
                sdk_image = image.cv2image(rgb, bgr=False, copy=False)
            prepared = time.perf_counter_ns()
            if split:
                outputs = detector.net.forward_image(sdk_image, mean=[0., 0., 0.], scale=[1/255]*3, copy_result=True)
                forwarded = time.perf_counter_ns()
                if tuning.get('borrow_heads'):
                    copy_owned_heads(outputs, destination_views[slot], tensor.tensor_to_numpy_float32)
                else:
                    for stride, (destination_b, destination_c) in zip((8, 16, 32), head_views(head_slots[slot])):
                        source_b, source_c = detector.head(outputs, stride)
                        np.copyto(destination_b, source_b)
                        np.copyto(destination_c, source_c)
                detector.checked_shapes = True
                detector.last_forward_ms = (forwarded-prepared)/1e6
                detector.last_decode_ms = (time.perf_counter_ns()-forwarded)/1e6
                objects = None
            else:
                raw = detector.detect(sdk_image, conf_th=.2, iou_th=.7)
                objects = np.asarray([[o.x, o.y, o.w, o.h, o.score] for o in raw], dtype=np.float64).reshape(-1, 5)
            done = time.perf_counter_ns()
            if mailbox is not None:
                mailbox.publish(lease, sample, [wait_start, offer, copied, prepared, done, due or 0],
                                detector.last_forward_ms, detector.last_decode_ms)
            else:
                timing = dict(offer_ns=offer, a_done_ns=done, backpressure_ms=(offer-wait_start)/1e6,
                              source_due_ns=due,
                              copy_ms=(copied-offer)/1e6, prep_ms=(prepared-offer)/1e6,
                              npu_forward_ms=detector.last_forward_ms, npu_decode_ms=detector.last_decode_ms,
                              a_ms=(done-offer)/1e6)
                while True:
                    try:
                        jobs.put((sample, slot, objects, timing), timeout=.1)
                        break
                    except queue.Full:
                        if stopping.is_set():
                            raise RuntimeError('postprocess worker failed')
        while True:
            if stopping.is_set() or not process.is_alive():
                raise RuntimeError('postprocess worker failed')
            try:
                if mailbox is not None:
                    mailbox.finish(timeout=.1)
                else:
                    jobs.put(None, timeout=.1)
                break
            except (queue.Full, TimeoutError):
                if stopping.is_set():
                    raise RuntimeError('postprocess worker failed')
        if not receive.poll(30):
            raise RuntimeError('postprocess completion timeout')
        output = receive.recv()
        if 'error' in output:
            raise RuntimeError(output)
        process.join(5)
        if process.is_alive() or process.exitcode != 0:
            raise RuntimeError('postprocess did not exit normally')
        harness_elapsed_ms = (time.perf_counter_ns()-wall_begin)/1e6
        wall_ms = processing_span_ms(output['rows'])
        cpu_ms = (time.process_time_ns()-cpu_begin)/1e6
    finally:
        gc_a = probe.stop()
        stopping.set()
        if process.is_alive():
            process.terminate()
            process.join(5)
        receive.close()
        # Closing bounded queues after the worker exits releases feeder threads.
        if jobs is not None:
            jobs.close()
            free_slots.close()
            jobs.join_thread()
            free_slots.join_thread()
    rows = output['rows']
    assert [r['frame'] for r in rows] == [s['frame'] for s, _ in inputs]
    keys = ['copy_ms', 'prep_ms', 'npu_forward_ms', 'npu_decode_ms', 'b_decode_ms', 'post_glint_ms', 'a_ms', 'nms_scene_ms',
            'post_ms', 'native_inner_ms', 'queue_ms', 'age_ms', 'backpressure_ms']
    if source_hz:
        keys.append('source_age_ms')
    return dict(mode='native_process_split' if split else 'native_process', rows=rows, worker_info=dict(a=worker_a, b=worker_b),
                wall_ms=wall_ms, throughput_hz=len(rows)*1000/wall_ms, process_cpu_ms=cpu_ms+output['cpu_ms'],
                harness_elapsed_ms=harness_elapsed_ms,
                synthetic_source_hz=source_hz,
                tuning=tuning, gc_profiles=dict(a=gc_a, b=output['gc_profile']),
                transport=transport, transport_metadata_bytes=len(mailbox.packets)+len(mailbox.meta)*8 if mailbox is not None else None,
                worker_thread_cpu_ms=dict(a=cpu_ms, b=output['cpu_ms']), cpu_time_scope='whole process including helper threads',
                dropped=0, shared_pixel_bytes=len(pixels), shared_head_bytes=HEAD_FLOATS*2*4,
                summary={key: stats([r[key] for r in rows]) for key in keys},
                completion_interval_ms=stats([(b['done_ns']-a['done_ns'])/1e6 for a, b in zip(rows, rows[1:])]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['bundle', 'library', 'npu-model', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--cycles', type=int, default=2)
    p.add_argument('--cpu-a', type=int, default=0)
    p.add_argument('--cpu-b', type=int, default=1)
    p.add_argument('--paced-source-hz', type=float, default=0., help='Only split-process mode, synthetic saved-input arrival pacing; original PTS unchanged')
    a = p.parse_args()
    if a.output.exists() or a.cycles < 1 or a.cpu_a == a.cpu_b or not np.isfinite(a.paced_source_hz) or a.paced_source_hz < 0:
        raise ValueError('New output, positive cycles and distinct cores required')
    available = os.sched_getaffinity(0)
    if not {a.cpu_a, a.cpu_b} <= available:
        raise ValueError('Requested cores unavailable')
    cv2.setNumThreads(1)
    os.sched_setaffinity(0, {a.cpu_a})
    fixture = json.loads((a.bundle/'fixture.json').read_text())
    assert fixture['crop_xywh'] == [400, 440, 1300, 260]
    assert sha(a.npu_model) == fixture['npu_model_sha256']
    inputs = []
    for s in fixture['frames']:
        path = a.bundle/s['path']
        assert sha(path) == s['sha256']
        frame = cv2.imread(str(path))
        assert frame.shape == (260, 1300, 3)
        frame.setflags(write=False)
        inputs.append((s, frame))
    from maixcam2_yolo_raw import RawYOLO26
    mud = a.bundle/'native-glint-npu.mud'
    mud.write_text('[basic]\ntype = axmodel\nmodel_npu = '+str(a.npu_model)+'\nmodel_vnpu = '+str(a.npu_model)+'\n\n[extra]\nmodel_type = yolo26\ntype = detector\ninput_type = rgb\nlabels = steel_ball\ninput_cache = true\noutput_cache = true\ninput_cache_flush = true\noutput_cache_inval = true\nmean = 0,0,0\nscale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n')
    detector = RawYOLO26(str(mud), integer_boxes=False)
    native = NativeWhiteGlint(a.library)
    warm = dict(fixture, frames=fixture['frames'][:8])
    for mode in ['python_serial', 'native_serial', 'native_dual']:
        run_mode(mode, inputs[:8], warm, detector, native, a.cpu_a, a.cpu_b)
    runs = []
    # Reverse order inside each cycle, covering both warm-up and drift bias.
    order = ['python_serial', 'native_serial', 'native_dual', 'native_process', 'native_process_split',
             'native_process_split', 'native_process', 'native_dual', 'native_serial', 'python_serial']
    if a.paced_source_hz:
        order = ['native_process_split', 'native_process_split']
    for cycle in range(a.cycles):
        for mode in order:
            result = (run_process(inputs, fixture, detector, a.library, a.cpu_a, a.cpu_b, split=mode == 'native_process_split', source_hz=a.paced_source_hz)
                      if mode.startswith('native_process') else run_mode(mode, inputs, fixture, detector, native, a.cpu_a, a.cpu_b))
            result['cycle'] = cycle
            runs.append(result)
            print(json.dumps(dict(cycle=cycle, mode=mode, hz=result['throughput_hz'],
                                  age=result['summary']['age_ms'], post=result['summary']['post_ms'])), flush=True)
    baseline = runs[0]['rows']
    maximum = 0.
    for run in runs:
        for x, y in zip(baseline, run['rows']):
            for key in ['frame', 'pts', 'time_base', 'npu_signature', 'npu_candidates',
                        'scene_candidates', 'gate_applied', 'state', 'lock_reason', 'reason', 'glint_calls']:
                assert x[key] == y[key], (run['mode'], x['frame'], key, x[key], y[key])
            for key in ['coarse_center', 'raw_glint_center']:
                assert (x[key] is None) == (y[key] is None)
                if x[key] is not None:
                    delta = float(np.linalg.norm(np.asarray(x[key])-y[key]))
                    assert delta < 1e-8, (run['mode'], x['frame'], key, delta)
                    maximum = max(maximum, delta)
    modes = sorted(set(order))
    summary = {}
    for mode in modes:
        chosen = [r for r in runs if r['mode'] == mode]
        rr = [row for r in chosen for row in r['rows']]
        summary[mode] = dict(frames=len(rr), throughput_hz=len(rr)*1000/sum(r['wall_ms'] for r in chosen),
                             metrics={k: stats([row[k] for row in rr]) for k in chosen[0]['summary']},
                             run_throughput_hz=stats([r['throughput_hz'] for r in chosen]),
                             completion_interval_ms=stats([v for r in chosen for v in
                                                          [(b['done_ns']-a['done_ns'])/1e6 for a, b in zip(r['rows'], r['rows'][1:])]]))
    output = dict(scope=__doc__, runs=runs, summary=summary, max_center_delta_px=maximum,
                  same_frame_npu_drives_identity=True, exact_order_no_drops=True,
                  input_bytes=sum(im.nbytes for _, im in inputs), max_inflight=2,
                  fixture_sha256=sha(a.bundle/'fixture.json'), npu_model_sha256=sha(a.npu_model),
                  environment=dict(platform=platform.platform(), python=platform.python_version(),
                                   python_opencv=cv2.__version__, native_opencv=native.opencv_version,
                                   numpy=np.__version__, cores=sorted(available)),
                  source_time_not_retimed=True, camera_timing_measured=False, calibration_qualified=False)
    a.output.write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    native.close()
    print(json.dumps(dict(summary=summary, max_center_delta_px=maximum)), flush=True)


if __name__ == '__main__':
    main()
