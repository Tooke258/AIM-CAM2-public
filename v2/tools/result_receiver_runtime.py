"""Bounded receiver/compute/log owners. No camera or actuator access.

Worker-mode submit() does no user computation, JSON encoding or disk I/O.
Inline mode executes light computation after ACK, avoiding a worker wakeup.
Processors receive an owned frame copy and read-only hello, and return a new dict.
ACK means wire receipt, not successful computation, logging or RL consumption.
"""
from collections import deque
import copy
import json
import math
from pathlib import Path
import queue
import threading
import time


class TimingMoments:
    """Constant-memory population variance; no retained frame history."""
    def __init__(self):self.n=0;self.mean=0.;self.m2=0.;self.maximum=0.
    def add(self,value):
        self.n+=1;delta=value-self.mean;self.mean+=delta/self.n
        self.m2+=delta*(value-self.mean);self.maximum=max(self.maximum,value)
    def snapshot(self):
        variance=max(0.,self.m2/self.n) if self.n else None
        return dict(n=self.n,mean_ms=self.mean if self.n else None,max_ms=self.maximum if self.n else None,
            population_variance_ms2=variance,std_ms=math.sqrt(variance) if variance is not None else None)


class RotatingEventLog:
    def __init__(self, directory, *, capacity=256, max_bytes=8*1024*1024, max_files=8):
        if any(type(v) is not int or v<1 for v in (capacity,max_bytes,max_files)):
            raise ValueError('Positive integer log bounds required')
        self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=False)
        self.queue=queue.Queue(capacity);self.max_bytes=max_bytes;self.max_files=max_files
        self.stop=threading.Event();self.lock=threading.Lock();self.closed=False;self.error=None
        self.counts=dict(offered=0,written=0,dropped=0,oversized=0,high_water=0)
        self.thread=threading.Thread(target=self._run,name='aim-receiver-log',daemon=True);self.thread.start()

    def offer(self,event):
        with self.lock:
            if self.closed:raise RuntimeError('Event log closed')
            self.counts['offered']+=1
            if self.error is not None:self.counts['dropped']+=1;return False
            try:self.queue.put_nowait(event)
            except queue.Full:self.counts['dropped']+=1;return False
            self.counts['high_water']=max(self.counts['high_water'],self.queue.qsize())
        return True

    def snapshot(self):
        with self.lock:return dict(self.counts,capacity=self.queue.maxsize,max_bytes=self.max_bytes,
            max_files=self.max_files,error=self.error,closed=self.closed,queued=self.queue.qsize())

    def _run(self):
        file=None;paths=deque();size=0;index=0
        try:
            while not self.stop.is_set() or not self.queue.empty():
                try:event=self.queue.get(timeout=.1)
                except queue.Empty:continue
                data=(json.dumps(event,allow_nan=False,separators=(',',':'))+'\n').encode('utf-8')
                if len(data)>self.max_bytes:
                    with self.lock:self.counts['oversized']+=1
                    continue
                if file is None or size+len(data)>self.max_bytes:
                    if file:file.close();file=None
                    # Delete before opening so even rotation stays within the cap.
                    if len(paths)>=self.max_files:paths.popleft().unlink()
                    path=self.directory/f'events-{index:08d}.jsonl';index+=1
                    file=path.open('xb',buffering=65536);paths.append(path);size=0
                file.write(data);size+=len(data)
                with self.lock:self.counts['written']+=1
                # Periodic flushing is owned by this thread, never the receiver.
                if self.queue.empty():file.flush()
        except Exception as error:
            with self.lock:self.error=f'{type(error).__name__}: {error}'[:240]
        finally:
            if file:
                try:file.close()
                except OSError as error:
                    with self.lock:self.error=self.error or str(error)[:240]

    def close(self,timeout=3.):
        with self.lock:self.closed=True
        self.stop.set();self.thread.join(timeout)
        if self.thread.is_alive():raise TimeoutError('Event log drain timed out')
        return self.snapshot()


class LatestResultRuntime:
    def __init__(self, *, processor=None, event_log=None, max_age_ms=100.,compute_mode='worker'):
        if isinstance(max_age_ms,bool) or not math.isfinite(max_age_ms) or max_age_ms<=0:
            raise ValueError('Positive finite freshness limit required')
        self.processor=processor;self.log=event_log;self.max_age_ms=max_age_ms
        if compute_mode not in ('inline','worker'):raise ValueError('Invalid compute mode')
        self.compute_mode=compute_mode;self.active_inline=0
        self.condition=threading.Condition();self.pending=None;self.latest=None;self.hello=None
        self.generation=0;self.connected=False;self.stopping=False;self.closed=False
        self.last_packet_ns=None;self.last_frame_ns=None;self.error=None;self.link_error=None
        self.last_received_id=None;self.incoming_current_ok=False
        self.timings={key:TimingMoments() for key in ('board_read_to_detection','board_detection_to_encode',
            'pc_receive_to_compute_begin','pc_compute','pc_receive_to_ready')}
        self.counts=dict(received_frames=0,sequence_gaps=0,compute_replaced=0,processed=0,
            processing_errors=0,old_session_discarded=0,connections=0)
        self.thread=None
        if compute_mode=='worker':
            self.thread=threading.Thread(target=self._run,name='aim-result-compute',daemon=True);self.thread.start()

    def submit(self,event):
        kind=event['event'];inline_job=None
        with self.condition:
            if self.stopping:raise RuntimeError('Receiver runtime closing')
            self.last_packet_ns=time.monotonic_ns()
            if kind=='hello':
                if self.pending is not None:self.counts['old_session_discarded']+=1
                self.generation+=1;self.hello=event['metadata'];self.latest=None;self.pending=None
                self.connected=True;self.error=None;self.link_error=None;self.last_frame_ns=None
                self.last_received_id=None;self.incoming_current_ok=False
                self.counts['connections']+=1
            elif kind=='frame':
                if not self.connected or event['session_id']!=self.hello['session_id']:
                    raise ValueError('Frame outside current session')
                self.counts['received_frames']+=1
                self.counts['sequence_gaps']+=event['application_sequence_gap']
                self.last_frame_ns=event['receiver_ns']
                self.last_received_id=event['frame_id']
                self.incoming_current_ok=bool(event['pixel'] is not None and event['current_association']
                    and event['target_locked'] and not event['prediction_used'])
                job=(dict(event),self.hello,self.generation)
                if self.compute_mode=='inline':inline_job=job;self.active_inline+=1
                else:
                    if self.pending is not None:self.counts['compute_replaced']+=1
                    self.pending=job;self.condition.notify()
            elif kind=='end':self.connected=False
        try:
            if self.log:self.log.offer(dict(channel='wire',value=event))
            if inline_job is not None:self._process(*inline_job)
        finally:
            if inline_job is not None:
                with self.condition:self.active_inline-=1;self.condition.notify_all()

    def disconnect(self,error=None):
        with self.condition:
            self.connected=False;self.link_error=str(error)[:240] if error else None

    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.pending is not None or self.stopping)
                if self.pending is None:return
                frame,hello,generation=self.pending;self.pending=None
            self._process(frame,hello,generation)

    def _process(self,frame,hello,generation):
        started=time.monotonic_ns()
        failure=None
        try:
            computed=self.processor(copy.deepcopy(frame),hello) if self.processor else {}
            if not isinstance(computed,dict):raise TypeError('Processor must return a dict')
        except Exception as error:
            computed={};failure=f'{type(error).__name__}: {error}'[:240]
        ready=time.monotonic_ns()
        value=dict(schema='aim-latest-observation-v1',session_id=frame['session_id'],frame_id=frame['frame_id'],
            read_ns=frame['read_ns'],result_ns=frame['result_ns'],send_ns=frame['send_ns'],
            receiver_ns=frame['receiver_ns'],ready_pc_ns=ready,compute_begin_pc_ns=started,
            timestamp_reference='camera_read_return',exposure_timestamp_valid=False,
            clock_id=hello.get('clock',{}).get('clock_id'),
            calibration_id=hello.get('calibration_id','pending'),roi_xywh=hello.get('pixel',{}).get('roi_xywh'),
            observation_type=frame['observation_type'],pixel=frame['pixel'],state=frame['state'],
            current_association=frame['current_association'],target_locked=frame['target_locked'],prediction_used=frame['prediction_used'],
            detector_confidence=frame['detector_confidence'],
            estimated_read_receive_age_ms=frame.get('estimated_read_receive_age_ms'),
            clock_exchange_age_ms=frame.get('clock_exchange_age_ms'),
            clock_assumption='recent two-way offset interval; negligible drift, not exposure or hardware synchronized',
            computation=computed,processing_error=failure,metric_valid=False,ball_center_valid=False)
        with self.condition:
            if generation!=self.generation:
                self.counts['old_session_discarded']+=1;return
            self.latest=value;self.counts['processed']+=1
            for key,elapsed in dict(board_read_to_detection=frame['result_ns']-frame['read_ns'],
                board_detection_to_encode=frame['send_ns']-frame['result_ns'],
                pc_receive_to_compute_begin=started-frame['receiver_ns'],pc_compute=ready-started,
                pc_receive_to_ready=ready-frame['receiver_ns']).items():self.timings[key].add(elapsed/1e6)
            if failure:self.counts['processing_errors']+=1
            self.error=failure
        if self.log:self.log.offer(dict(channel='result',value=value))

    def snapshot(self, *, now_ns=None):
        now=time.monotonic_ns() if now_ns is None else now_ns
        with self.condition:
            value=self.latest;connected=self.connected;counts=dict(self.counts)
            incoming_ok=self.incoming_current_ok
            out=dict(connected=connected,counts=counts,pending=self.pending is not None,
                compute_mode=self.compute_mode,active_inline=self.active_inline,
                timings={key:value.snapshot() for key,value in self.timings.items()},
                closed=self.closed,processing_error=self.error,link_error=self.link_error,
                last_received_frame_id=self.last_received_id,
                newer_observation_pending=self.last_received_id is not None and (value is None or value['frame_id']!=self.last_received_id),
                packet_silence_ms=None if self.last_packet_ns is None else (now-self.last_packet_ns)/1e6,
                frame_silence_ms=None if self.last_frame_ns is None else (now-self.last_frame_ns)/1e6,
                latest=value)
        out['latest']=copy.deepcopy(value)
        # Age changes on every consumer read; repeated frame IDs never become new samples.
        age=None
        if value is not None and value['estimated_read_receive_age_ms'] is not None:
            delta=(now-value['receiver_ns'])/1e6
            age=[v+delta for v in value['estimated_read_receive_age_ms']]
        fresh=age is not None and 0<=age[0]<=age[1]<=self.max_age_ms
        available=(value is not None and value['pixel'] is not None and value['current_association'] and value['target_locked']
                   and not value['prediction_used'] and value['processing_error'] is None)
        position=value['computation'].get('candidate_position_mm') if value is not None else None
        position_available=(value is not None and value['computation'].get('candidate_available') is True
            and type(position) in (int,float) and math.isfinite(position))
        out.update(estimated_observation_age_ms=age,freshness='within_limit' if fresh else
            'unknown' if age is None else 'stale_or_uncertain',
            observation_available=bool(available),current_observation_usable=bool(connected and fresh and available and incoming_ok),
            position_candidate_usable=bool(connected and fresh and available and incoming_ok and position_available),
            max_age_ms=self.max_age_ms)
        if self.log:out['log']=self.log.snapshot()
        return out

    def close(self,timeout=3.):
        with self.condition:self.stopping=True;self.connected=False;self.condition.notify_all()
        if self.thread is not None:
            self.thread.join(timeout)
            if self.thread.is_alive():raise TimeoutError('Result computation failed to stop')
        else:
            with self.condition:
                if not self.condition.wait_for(lambda:not self.active_inline,timeout):raise TimeoutError('Inline computation failed to stop')
        if self.log:self.log.close(timeout)
        with self.condition:self.closed=True
        return self.snapshot()
