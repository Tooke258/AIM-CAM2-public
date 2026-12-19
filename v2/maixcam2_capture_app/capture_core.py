"""Bounded RAM-first NV21 acquisition. No Maix imports or hardware on import."""
import hashlib
import json
import math
import os
import shutil
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from roi_geometry import DEFAULT_ROI, ROI_FIELDS, validate_roi

APP_ID = 'aim_material_capture'
VERSION = '0.2.0'
MIB = 1024 * 1024
LABELS = ('static', 'slow', 'fast', 'empty', 'light_noise', 'distance', 'calibration')
DEFAULTS = dict(roi=list(DEFAULT_ROI), fps=30, source_fps=0, seconds=15, ram_mib=512,
                exposure_us=8000, gain=1024, label='static')
TIMING_COLUMNS = ('read_start_ns', 'read_return_ns', 'copy_done_ns')


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    temporary.replace(path)


def validate_settings(value):
    if not isinstance(value, dict):
        raise ValueError('Capture settings must be an object')
    result = dict(DEFAULTS)
    result.update({k: v for k, v in value.items() if k in DEFAULTS})
    result['roi'] = validate_roi(result['roi'])
    for key, low, high in [('seconds', 1, 120), ('ram_mib', 64, 2048),
                           ('exposure_us', 100, 30000), ('gain', 256, 16384)]:
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError('%s must be an integer in %d..%d' % (key, low, high))
    if type(result['fps']) is not int or result['fps'] not in (30, 60):
        raise ValueError('FPS must be 30 or 60')
    if type(result['source_fps']) is not int or result['source_fps'] not in (0, 30, 60):
        raise ValueError('Camera FPS must be 0 (follow save FPS), 30 or 60')
    camera_fps = source_rate(result)
    if camera_fps < result['fps'] or camera_fps % result['fps']:
        raise ValueError('Camera FPS must be an integer multiple of save FPS')
    if result['exposure_us'] >= 1_000_000 / camera_fps:
        raise ValueError('Exposure must be shorter than the camera frame period')
    if result['label'] not in LABELS:
        raise ValueError('Unknown scene label')
    return result


def source_rate(settings):
    return settings.get('source_fps', 0) or settings['fps']


def next_capture_mode(settings):
    modes = ((60, 30), (60, 60), (30, 30))  # camera / save; legacy 30 cycles to the preferred profile.
    current = (source_rate(settings), settings['fps'])
    source, saved = modes[(modes.index(current)+1) % len(modes)]
    return validate_settings(dict(settings, source_fps=source, fps=saved))


def load_settings(path, shared_path=None):
    """Import tracking ROI only on first use. Never write tracking settings."""
    try:
        return validate_settings(json.loads(Path(path).read_text(encoding='utf-8'))), ''
    except FileNotFoundError:
        settings = dict(DEFAULTS)
        if shared_path is not None:
            try:
                settings['roi'] = tracking_roi(shared_path)
            except (OSError, ValueError, TypeError, KeyError):
                pass
        return validate_settings(settings), ''
    except (OSError, ValueError, TypeError) as error:
        return validate_settings({}), 'Capture settings reset: ' + str(error)


def tracking_roi(path):
    shared = json.loads(Path(path).read_text(encoding='utf-8'))
    return validate_roi([shared[k] for k in ROI_FIELDS])


def available_memory():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    raise RuntimeError('Linux MemAvailable is unavailable')


def make_plan(settings, available_bytes):
    settings = validate_settings(settings)
    # Leave at least 256 MiB and at least half the currently available RAM.
    safe_bytes = min(settings['ram_mib'] * MIB, available_bytes // 2,
                     max(0, available_bytes - 256 * MIB))
    w, h = settings['roi'][2:]
    stride = source_rate(settings)//settings['fps']
    bookkeeping_bytes = 32+16*stride  # selected timing/index and every successful SDK read.
    frame_bytes = w * h * 3 // 2
    requested_frames = math.ceil(settings['seconds'] * settings['fps']) + 2
    capacity = min(requested_frames, safe_bytes // (frame_bytes + bookkeeping_bytes))
    if capacity < settings['fps']:
        raise ValueError('Not enough safe RAM for even one second; reduce ROI or RAM use')
    return dict(frame_bytes=frame_bytes, capacity=capacity,
                allocated_bytes=capacity * (frame_bytes + bookkeeping_bytes), available_bytes=available_bytes,
                camera_fps_requested=source_rate(settings), saved_fps_requested=settings['fps'],
                selection_stride=stride, bookkeeping_bytes_per_saved_frame=bookkeeping_bytes,
                safe_budget_bytes=safe_bytes, requested_seconds=settings['seconds'],
                nominal_capacity_seconds=capacity / settings['fps'],
                capacity_limited=capacity < requested_frames)


class FramePacket:
    """Keep SDK image and byte owners alive until the ROI has been copied."""
    def __init__(self, raw, owner, read_start_ns, read_return_ns):
        self.raw, self.owner = raw, owner
        self.read_start_ns, self.read_return_ns = read_start_ns, read_return_ns

    def close(self):
        self.raw = self.owner = None


def copy_nv21(raw, roi, destination):
    x, y, w, h = roi
    if raw.dtype != np.uint8 or raw.shape != (1620, 1920) or not raw.flags.c_contiguous:
        raise ValueError('Expected packed 1920x1080 NV21 source')
    if (destination.dtype != np.uint8 or destination.shape != (h * 3 // 2, w)
            or not destination.flags.c_contiguous or not destination.flags.writeable):
        raise ValueError('Invalid owned NV21 destination')
    destination[:h] = raw[y:y+h, x:x+w]
    destination[h:] = raw[1080+y//2:1080+(y+h)//2, x:x+w]


def frame_row(index, timings, frame_bytes, sdk_read_indices=None):
    row = dict(frame_id=index, offset_bytes=index * frame_bytes, length_bytes=frame_bytes,
                **dict(zip(TIMING_COLUMNS, map(int, timings[index]))),
                source_frame_id=None, exposure_timestamp_ns=None)
    if sdk_read_indices is not None:
        row['sdk_read_index'] = int(sdk_read_indices[index])
    return row


def timing_summary(timings, count, fps):
    if count == 0:
        return dict(read_hz=None, interval_ms=None, long_read_intervals=0)
    delta = np.diff(timings[:count, 1]).astype(np.float64) / 1e6
    return dict(read_hz=(count-1) * 1000 / delta.sum() if len(delta) and delta.sum() > 0 else None,
                interval_ms=dict(mean=float(delta.mean()), p95=float(np.percentile(delta, 95)),
                                 maximum=float(delta.max())) if len(delta) else None,
                long_read_intervals=int(np.count_nonzero(delta > 1500 / fps)),
                long_interval_definition='read-return interval > 1.5 requested frame periods; not a sensor drop count')


def save_session(directory, buffer, timings, count, metadata, progress=lambda _: None,
                 *, sdk_read_indices=None, source_timings=None, source_count=0):
    """Only publish complete files after fsync; failed saves retain RAM for retry."""
    directory = Path(directory)
    committed = directory / 'session.json'
    if committed.exists() and json.loads(committed.read_text())['state'] == 'complete':
        raise ValueError('Refusing to overwrite a completed session')
    # A previous attempt may have renamed one file before its peer failed.
    # Return these session-owned files to staging so retries can reclaim space.
    audited = sdk_read_indices is not None and source_timings is not None
    if audited:
        if not 0 <= source_count <= len(source_timings) or count > len(sdk_read_indices):
            raise ValueError('Invalid SDK read audit count')
        previous = -1
        for i in range(count):
            read_index = int(sdk_read_indices[i])
            if not previous < read_index < source_count or not np.array_equal(timings[i,:2], source_timings[read_index]):
                raise ValueError('Saved frame does not match its SDK read')
            previous = read_index
    names = ('frames.nv21', 'frames.jsonl') + (('sdk_reads.jsonl',) if audited else ())
    for name in names:
        final = directory/name
        if final.exists():
            final.replace(directory/(name+'.part'))
    frame_bytes = buffer.shape[1] * buffer.shape[2]
    required = count * frame_bytes + count * 512 + source_count*256 + 2 * MIB
    # A retry truncates only this session's own partial files.
    reclaim = sum((directory/(n+'.part')).stat().st_size for n in names if (directory/(n+'.part')).exists())
    if shutil.disk_usage(directory).free + reclaim < required:
        raise OSError('Not enough storage; free space then tap RETRY SAVE')
    payload = directory / 'frames.nv21.part'
    digest = hashlib.sha256()
    with payload.open('wb') as out:
        for start in range(0, count, max(1, 8 * MIB // frame_bytes)):
            end = min(count, start + max(1, 8 * MIB // frame_bytes))
            chunk = memoryview(buffer[start:end]).cast('B')
            if out.write(chunk) != len(chunk):
                raise OSError('Short raw-data write')
            digest.update(chunk)
            progress(end / max(1, count))
        out.flush()
        os.fsync(out.fileno())
    index_path = directory / 'frames.jsonl.part'
    index_digest = hashlib.sha256()
    with index_path.open('wb') as out:
        for i in range(count):
            line = (json.dumps(frame_row(i, timings, frame_bytes, sdk_read_indices), separators=(',', ':')) + '\n').encode()
            if out.write(line) != len(line):
                raise OSError('Short frame-index write')
            index_digest.update(line)
        out.flush()
        os.fsync(out.fileno())
    audit_digest = hashlib.sha256()
    if audited:
        selected = {int(sdk_read_indices[i]): i for i in range(count)}
        with (directory/'sdk_reads.jsonl.part').open('wb') as out:
            for i in range(source_count):
                stride=metadata.get('selection',{}).get('stride',1)
                decision='saved' if i in selected else ('intentional_skip' if i%stride else 'selected_copy_failed')
                line = (json.dumps(dict(sdk_read_index=i, read_start_ns=int(source_timings[i,0]),
                    read_return_ns=int(source_timings[i,1]), saved_frame_id=selected.get(i),
                    decision=decision),separators=(',',':'))+'\n').encode()
                if out.write(line) != len(line):
                    raise OSError('Short SDK read-index write')
                audit_digest.update(line)
            out.flush()
            os.fsync(out.fileno())
    payload.replace(directory/'frames.nv21')
    index_path.replace(directory/'frames.jsonl')
    if audited:
        (directory/'sdk_reads.jsonl.part').replace(directory/'sdk_reads.jsonl')
    result = dict(metadata, state='complete', frame_count=count, frame_bytes=frame_bytes,
                  payload_bytes=count*frame_bytes, payload_sha256=digest.hexdigest(),
                  index_sha256=index_digest.hexdigest(), saved_utc=datetime.now(timezone.utc).isoformat())
    if audited:
        result['sdk_reads_sha256'] = audit_digest.hexdigest()
    # Sync directory entries on the board as well as the file contents.
    if os.name == 'posix':
        fd = os.open(str(directory), os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    atomic_json(committed, result)
    return result


class CaptureJob:
    """One camera-owning worker. GUI only reads snapshots and sets stop/retry."""
    def __init__(self, data_root, settings, backend_factory, context=None,
                 memory_probe=available_memory, clock=time.monotonic_ns, countdown_seconds=3):
        self.data_root = Path(data_root)
        self.settings = validate_settings(settings)
        self.backend_factory, self.context = backend_factory, dict(context or {})
        self.memory_probe, self.clock = memory_probe, clock
        self.countdown_seconds = countdown_seconds
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._status = dict(state='IDLE', frames=0, saved_fraction=0.)
        self.thread = None
        self.buffer = self.timings = self.directory = self.metadata = None
        self.sdk_read_indices = self.source_timings = None
        self.source_count = 0
        self.count = 0

    def update(self, **fields):
        with self._lock:
            self._status.update(fields)

    def snapshot(self):
        with self._lock:
            return dict(self._status)

    def start(self):
        if self.thread is not None:
            raise RuntimeError('Capture job already started')
        self.thread = threading.Thread(target=self._run, name='material-capture', daemon=False)
        self.update(state='ARMING')
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def retry_save(self):
        if self.snapshot()['state'] != 'SAVE_FAILED' or (self.thread and self.thread.is_alive()):
            return False
        self.update(state='SAVING', error='')
        self.thread = threading.Thread(target=self._save, name='material-save', daemon=False)
        self.thread.start()
        return True

    def _save(self):
        try:
            self.update(state='SAVING', saved_fraction=0.)
            result = save_session(self.directory, self.buffer, self.timings, self.count, self.metadata,
                                  lambda fraction: self.update(saved_fraction=fraction),
                                  sdk_read_indices=self.sdk_read_indices, source_timings=self.source_timings,
                                  source_count=self.source_count)
            self.buffer = self.timings = self.sdk_read_indices = self.source_timings = None
            self.update(state='DONE', saved_fraction=1., result=result)
        except Exception as error:
            self.update(state='SAVE_FAILED', error=str(error))

    def _run(self):
        backend = None
        fatal = None
        timeouts = 0
        try:
            plan = make_plan(self.settings, self.memory_probe())
            self.data_root.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            self.directory = self.data_root / (stamp + '-' + uuid.uuid4().hex[:8])
            self.directory.mkdir(exist_ok=False)
            self.metadata = dict(schema='aim-material-nv21-v1', app_id=APP_ID, version=VERSION,
                state='incomplete', created_utc=datetime.now(timezone.utc).isoformat(),
                settings=self.settings, source_size=[1920, 1080], pixel_format='NV21',
                roi_coordinates='full-source even-aligned XYWH; no resize', plan=plan,
                frame_bytes=plan['frame_bytes'], context=self.context,
                timestamp_clock='CAM2 CLOCK_MONOTONIC nanoseconds',
                timestamp_event='camera.read() return, not exposure',
                exposure_timestamp_valid=False, source_frame_id_valid=False,
                independent_exposure_count_verified=False,
                utc_clock_qualified=False,
                frame_id_definition='successful copied SDK reads, zero-based software sequence')
            atomic_json(self.directory/'session.json', self.metadata)
            if shutil.disk_usage(self.directory).free < plan['capacity']*plan['frame_bytes'] + 4*MIB:
                raise OSError('Not enough storage for this capture plan')
            w, h = self.settings['roi'][2:]
            self.update(plan=plan, directory=str(self.directory), message='Allocating and touching RAM...')
            self.buffer = np.empty((plan['capacity'], h*3//2, w), np.uint8)
            self.timings = np.zeros((plan['capacity'], 3), np.int64)
            self.sdk_read_indices = np.zeros(plan['capacity'], np.int64)
            self.source_timings = np.zeros((plan['capacity']*plan['selection_stride'], 2), np.int64)
            self.buffer.fill(0)  # Page faults belong to ARMING, not acquisition.
            if self.stop_event.is_set():
                self.metadata['stop_reason'] = 'user_stop_before_camera'
            else:
                self.update(message='Opening camera and settling exposure...')
                backend = self.backend_factory(self.settings)
                self.metadata['capture_controls'] = backend.controls
                self.update(state='COUNTDOWN', message='Capture begins in 3 seconds', countdown=3)
                for remaining in range(self.countdown_seconds, 0, -1):
                    self.update(countdown=remaining)
                    if self.stop_event.wait(1.):
                        break
                if not self.stop_event.is_set():
                    backend.drain(3)
                begin = self.clock()
                self.metadata['capture_begin_ns'] = begin
                self.update(state='RECORDING', message='Recording raw ROI into RAM', frames=0, elapsed_s=0.)
                last_status = begin
                while not self.stop_event.is_set() and self.clock()-begin < self.settings['seconds']*1e9:
                    if self.count >= plan['capacity']:
                        break
                    packet = backend.read()
                    if packet is None:
                        timeouts += 1
                        if timeouts >= 3:
                            raise RuntimeError('Three camera read timeouts; partial capture retained')
                        continue
                    try:
                        if packet.read_return_ns < packet.read_start_ns:
                            raise ValueError('Invalid read timestamp order')
                        if self.source_count and packet.read_return_ns <= self.source_timings[self.source_count-1, 1]:
                            raise ValueError('Non-increasing SDK read-return timestamp')
                        index = self.source_count
                        self.source_timings[index] = packet.read_start_ns, packet.read_return_ns
                        self.source_count += 1
                        if index % plan['selection_stride'] == 0:
                            copy_nv21(packet.raw, self.settings['roi'], self.buffer[self.count])
                            self.timings[self.count] = packet.read_start_ns, packet.read_return_ns, self.clock()
                            self.sdk_read_indices[self.count] = index
                            self.count += 1
                    finally:
                        packet.close()
                    now = self.clock()
                    if now-last_status >= 250_000_000:
                        self.update(frames=self.count, source_reads=self.source_count,
                                    intentional_skips=self.source_count-(self.source_count+plan['selection_stride']-1)//plan['selection_stride'],
                                    elapsed_s=(now-begin)/1e9, timeouts=timeouts)
                        last_status = now
                self.metadata.update(capture_end_ns=self.clock(), read_timeouts=timeouts,
                    stop_reason=('user_stop' if self.stop_event.is_set() else
                                 'ram_capacity' if self.count >= plan['capacity'] else 'duration'))
                self.update(elapsed_s=(self.metadata['capture_end_ns']-begin)/1e9)
        except Exception as error:
            fatal = str(error)
            if self.metadata is not None:
                self.metadata.update(capture_error=fatal, stop_reason='capture_error')
        finally:
            if backend is not None:
                try:
                    backend.close()
                except Exception as error:
                    if self.metadata is not None:
                        self.metadata['camera_close_error'] = str(error)
            if self.metadata is not None and self.buffer is not None and self.timings is not None:
                self.metadata.setdefault('capture_end_ns', self.clock())
                self.metadata['read_timeouts'] = timeouts
                if 'capture_begin_ns' in self.metadata:
                    self.update(elapsed_s=(self.metadata['capture_end_ns']-self.metadata['capture_begin_ns'])/1e9)
                self.metadata.update(timing=timing_summary(self.timings, self.count, self.settings['fps']),
                                     requested_duration_completed=self.metadata.get('stop_reason') == 'duration')
                self.metadata['selection'] = dict(camera_fps_requested=source_rate(self.settings),
                    saved_fps_requested=self.settings['fps'], stride=plan['selection_stride'],
                    method='every Nth successful SDK read starting at index 0; no synthetic timestamps',
                    successful_sdk_reads=self.source_count, selected_frames=self.count,
                    intentional_skips=self.source_count-(self.source_count+plan['selection_stride']-1)//plan['selection_stride'],
                    unsaved_selected_reads=(self.source_count+plan['selection_stride']-1)//plan['selection_stride']-self.count,
                    source_timing=timing_summary(self.source_timings,self.source_count,source_rate(self.settings)),
                    hardware_frame_ids_verified=False)
                self.update(frames=self.count, capture_error=fatal)
                self._save()
            else:
                self.buffer = self.timings = self.sdk_read_indices = self.source_timings = None
                self.update(state='ERROR', error=fatal or 'Capture could not initialize')
