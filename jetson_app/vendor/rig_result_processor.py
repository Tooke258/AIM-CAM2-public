"""Read-only controller-log tail and existing rig candidate math for the service."""
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import threading
import time


class ControllerSnapshotTail:
    def __init__(self,path,*,stopwatch_frequency=None,capacity=4096,history_s=5.):
        if type(capacity) is not int or capacity<1 or not math.isfinite(history_s) or history_s<=0:
            raise ValueError('Invalid controller history bounds')
        if stopwatch_frequency is not None and (type(stopwatch_frequency) is not int or stopwatch_frequency<=0):
            raise ValueError('Positive integer stopwatch frequency required')
        self.path=Path(path);self.frequency=stopwatch_frequency;self.history_ns=int(history_s*1e9)
        self.samples=deque(maxlen=capacity);self.lock=threading.Lock();self.stop=threading.Event()
        self.error=None;self.epoch=0;self.accepted=0;self.rejected=0;self.offset=0;self.identity=None
        self.partial=b'';self.started=False;self.discard_line=False
        self.thread=threading.Thread(target=self._run,name='aim-controller-log',daemon=True);self.thread.start()

    def _poll(self):
        with self.path.open('rb') as file:
            import os
            stat=os.fstat(file.fileno());identity=(stat.st_dev,stat.st_ino)
            if self.identity is not None and (identity!=self.identity or stat.st_size<self.offset):
                with self.lock:self.samples.clear();self.epoch+=1
                self.offset=0;self.partial=b'';self.started=False
            self.identity=identity
            if not self.started:
                self.offset=max(0,stat.st_size-262144);self.discard_line=self.offset>0;self.started=True
            file.seek(self.offset);data=file.read(65536);self.offset=file.tell()
        parts=(self.partial+data).split(b'\n');self.partial=parts.pop()
        if len(self.partial)>65536:
            self.partial=b'';self.discard_line=True
            with self.lock:self.rejected+=1;self.error='Controller line exceeds 64 KiB'
        for raw in parts:
            if self.discard_line:self.discard_line=False;continue
            if not raw.strip():continue
            try:
                value=json.loads(raw.decode('utf-8-sig'))
                if 'pc_receive_ns' not in value:
                    ticks=value['receive_ticks']
                    if self.frequency is None or type(ticks) is not int:raise ValueError('Controller clock frequency required')
                    value['pc_receive_ns']=(ticks*1_000_000_000+self.frequency//2)//self.frequency
                stamp=value['pc_receive_ns']
                if type(stamp) is not int or stamp<0:raise ValueError('Invalid controller PC timestamp')
                with self.lock:
                    if self.samples and stamp<self.samples[-1]['pc_receive_ns']:
                        self.samples.clear();self.epoch+=1
                    self.samples.append(value);self.accepted+=1;self.error=None
            except (ValueError,KeyError,TypeError,UnicodeError) as error:
                with self.lock:self.rejected+=1;self.error=str(error)[:240]
        now=time.monotonic_ns()
        with self.lock:
            while self.samples and self.samples[0]['pc_receive_ns']<now-self.history_ns:self.samples.popleft()

    def _run(self):
        while not self.stop.is_set():
            try:self._poll()
            except OSError as error:
                with self.lock:self.error=str(error)[:240]
            self.stop.wait(.01)

    def snapshot(self):
        with self.lock:return list(self.samples),dict(epoch=self.epoch,error=self.error,accepted=self.accepted,
            rejected=self.rejected,retained=len(self.samples),capacity=self.samples.maxlen)

    def close(self):
        self.stop.set();self.thread.join(1.)
        if self.thread.is_alive():raise TimeoutError('Controller log reader failed to stop')


class RigResultProcessor:
    def __init__(self,bearing_path,pitch_path,geometry_path,controller,*,reference_epoch_confirmed=False):
        from pixel_bearing import PixelBearing
        from controller_pitch_reference import ControllerPitchReference
        from static_glint_rig_candidate import StaticGlintRigCandidate
        from rig_observation_joiner import RigObservationJoiner
        paths=list(map(Path,(bearing_path,pitch_path,geometry_path)))
        bearing,pitch,geometry=[json.loads(p.read_text(encoding='utf-8-sig')) for p in paths]
        self.joiner=RigObservationJoiner(PixelBearing(bearing),ControllerPitchReference(pitch,nominal_sign=-1),
            StaticGlintRigCandidate(paths[2]))
        paths.append(paths[2].parent/geometry['rig_reference'])
        self.config_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        self.controller=controller;self.confirmed=reference_epoch_confirmed
        self.initial_epoch=controller.snapshot()[1]['epoch']

    def __call__(self,frame,hello):
        samples,health=self.controller.snapshot()
        value=self.joiner.solve(frame,samples,frame.get('clock_offset_interval_ns'),
            reference_epoch_confirmed=self.confirmed and health['epoch']==self.initial_epoch)
        return value | dict(config_sha256=self.config_hashes,controller_reader=health,
            frame_pitch_timing_calibrated=False,metric_valid=False,ball_center_valid=False)
