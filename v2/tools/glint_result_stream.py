"""Single-client USB-network result server. One in flight and one replaceable slot."""
import ipaddress
from collections import deque
import json
import math
from pathlib import Path
import select
import socket
import threading
import time
import uuid
from light_schedule import NiceScope
from tracking_counts import TrackingCounts
from glint_result_protocol import (HELLO,FRAME,END,HEARTBEAT,ACK,SYNC,SYNC_REPLY,HELLO_ACK,
    ACK_BODY,SYNC_BODY,SYNC_REPLY_BODY,session_bytes,json_packet,envelope,recv_packet,observation,frame_packet)
from roi_geometry import DEFAULT_ROI,validate_roi


class ResultPublisher:
    def __init__(self,config,status_path,descriptor):
        self.enabled=bool(config.get('enabled',False));self.bind=str(config.get('bind','10.6.100.1'))
        self.roi=validate_roi(config.get('roi_xywh',list(DEFAULT_ROI)))
        ipaddress.IPv4Address(self.bind)
        self.port=int(config.get('port',18766));self.max_age_ms=float(config.get('max_age_ms',100))
        self.ack_timeout_ms=float(config.get('ack_timeout_ms',250))
        self.worker_nice=config.get('worker_nice')
        if self.worker_nice is not None and (type(self.worker_nice) is not int or self.worker_nice not in (-10,0)):
            raise ValueError('Result worker nice must be -10, 0 or None')
        self.worker_priority=None;self.worker_tid=None;self.status_tid=None
        handoff=config.get('handoff_ms',0.)
        if isinstance(handoff,bool):raise ValueError('Invalid result handoff budget')
        self.handoff_ms=float(handoff)
        if not math.isfinite(self.handoff_ms) or not 0<=self.handoff_ms<=2:
            raise ValueError('Result handoff budget must be in 0..2 ms')
        self.wakeup_mode=config.get('wakeup_mode','event')
        if self.wakeup_mode not in ('event','socket'):raise ValueError('Invalid result wakeup mode')
        if not 1024<=self.port<=65535 or not 10<=self.max_age_ms<=1000 or not 50<=self.ack_timeout_ms<=5000:
            raise ValueError('Invalid result endpoint/timeouts')
        self.status_path=Path(status_path);self.descriptor=dict(descriptor)
        capacity=config.get('timing_capacity',0)
        if type(capacity) is not int or not 0<=capacity<=512:raise ValueError('Timing capacity must be 0..512')
        self.timing_capacity=capacity;self.timing_tail=deque(maxlen=capacity)
        self.timing_stats={};self.timing_latest=None;self.timing_worst=None
        self.status_event=threading.Event();self.status_stop=threading.Event()
        self.session_id=str(uuid.uuid4());self.stop_event=threading.Event();self.wake=threading.Event();self.lock=threading.Lock()
        self.sent_condition=threading.Condition(self.lock);self.last_enqueued=-1
        self.handoff=dict(requested_ms=self.handoff_ms,waits=0,completed=0,timeouts=0,interrupted=0,total_wait_ms=0.,max_wait_ms=0.)
        self.pending=None;self.latest=None;self.first_result_ns=None;self.last_result_ns=None;self.last_frame=-1
        self.connected=False;self.closed=False;self.error=None;self.peer=None;self.state='starting'
        self.counts={k:0 for k in ['offered','sent','acked','no_peer','replaced','expired','disconnect_pending','close_pending','unconfirmed','connections','errors']}
        self.tracking=TrackingCounts()
        self.latency_total=0.;self.latency_max=0.;self.last_ack_rtt_ms=None
        self.wake_reader=self.wake_writer=None
        if self.enabled and self.wakeup_mode=='socket':
            self.wake_reader,self.wake_writer=socket.socketpair()
            self.wake_reader.setblocking(False);self.wake_writer.setblocking(False)
        self.status_thread=threading.Thread(target=self._status_run,name='aim-result-status',daemon=True)
        self.status_thread.start()
        self.thread=threading.Thread(target=self._run,name='aim-result-output',daemon=True);self.thread.start()

    def _notify_socket(self):
        writer=self.wake_writer
        if writer is not None:
            try:writer.send(b'\x01')
            except BlockingIOError:pass  # A full pipe is already readable.
            except OSError:
                if not self.stop_event.is_set():raise

    def _drain_socket(self):
        while True:
            try:
                if not self.wake_reader.recv(4096):break
            except BlockingIOError:break

    def offer(self,row):
        entered=time.monotonic_ns() if self.timing_capacity else None
        value=observation(row)
        can_wait=notify=False
        with self.lock:
            if entered is not None:value['_publication']=dict(offer_enter_ns=entered,offer_lock_ns=time.monotonic_ns())
            if self.closed:raise RuntimeError('Result publisher already closed')
            if value['frame_id']<=self.last_frame:raise ValueError('Result frame IDs must increase')
            self.last_frame=value['frame_id'];self.latest=value;self.counts['offered']+=1
            self.tracking.add(value['pixel'],value['state'])
            self.first_result_ns=value['result_ns'] if self.first_result_ns is None else self.first_result_ns
            self.last_result_ns=value['result_ns'];lat=(value['result_ns']-value['read_ns'])/1e6
            self.latency_total+=lat;self.latency_max=max(self.latency_max,lat)
            if self.connected:
                if self.pending is not None:self.counts['replaced']+=1
                if entered is not None:
                    value['_publication'].update(queued_ns=time.monotonic_ns(),notified_ns=None)
                self.pending=value;notify=True
                can_wait=self.enabled and self.handoff_ms>0
            elif self.enabled:self.counts['no_peer']+=1
        if notify:
            # send() can release the GIL and wake the socket owner before this
            # caller resumes. Never hold the publication lock across that wake.
            self.wake.set();self._notify_socket()
            if entered is not None:
                notified=time.monotonic_ns()
                with self.lock:
                    value['_publication']['notified_ns']=notified
                    # Sending may finish before the offer caller resumes.
                    sample=value.get('_publication_sample')
                    if sample is not None:sample['notified_ns']=notified
        if can_wait:
            # Release the GIL before the next SDK read. Wait only for local
            # sendall completion, never for a peer ACK or for NPU inference.
            # This is a requested wait budget, not a hard scheduler deadline.
            begin=time.monotonic_ns()
            with self.sent_condition:
                self.handoff['waits']+=1
                self.sent_condition.wait_for(lambda:self.last_enqueued>=value['frame_id'] or
                    not self.connected or self.closed or self.stop_event.is_set(),self.handoff_ms/1000)
                elapsed=(time.monotonic_ns()-begin)/1e6
                outcome='completed' if self.last_enqueued>=value['frame_id'] else (
                    'interrupted' if not self.connected or self.closed or self.stop_event.is_set() else 'timeouts')
                self.handoff[outcome]+=1;self.handoff['total_wait_ms']+=elapsed
                self.handoff['max_wait_ms']=max(self.handoff['max_wait_ms'],elapsed)

    def snapshot(self):
        with self.lock:
            counts=dict(self.counts)
            latest={k:v for k,v in self.latest.items() if not k.startswith('_')} if self.latest is not None else None
            span=(self.last_result_ns-self.first_result_ns) if self.first_result_ns is not None else 0
            return dict(protocol='AIMO',version=1,session_id=self.session_id,generated_ns=time.monotonic_ns(),
                enabled=self.enabled,bind=self.bind,port=self.port,state=self.state,connected=self.connected,
                peer=self.peer,closed=self.closed,error=self.error,counters=counts,latest=latest,tracking=self.tracking.snapshot(),
                result_hz=(counts['offered']-1)*1e9/span if span>0 else None,
                mean_read_result_ms=self.latency_total/counts['offered'] if counts['offered'] else None,
                max_read_result_ms=self.latency_max if counts['offered'] else None,last_ack_rtt_ms=self.last_ack_rtt_ms,
                max_age_ms=self.max_age_ms,ack_timeout_ms=self.ack_timeout_ms,angle_valid=False,ball_center_valid=False,
                worker_nice=self.worker_nice,worker_priority=self.worker_priority,worker_tid=self.worker_tid,
                status_tid=self.status_tid,handoff=dict(self.handoff),
                wakeup_mode=self.wakeup_mode,sender_timing=dict(capacity=self.timing_capacity,
                    stages={k:dict(n=v[0],mean_ms=v[1]/v[0],max_ms=v[2]) for k,v in self.timing_stats.items()},
                    latest=self.timing_latest,worst=self.timing_worst))

    def _status(self):
        # File I/O belongs to a separate, coalescing owner, never the sender.
        self.status_event.set()

    def _status_run(self):
        self.status_tid=threading.get_native_id()
        while True:
            self.status_event.wait(1.)
            self.status_event.clear()
            try:self._write_status()
            except Exception as error:
                with self.lock:self.error='Status writer: '+str(error)[:180]
            if self.status_stop.is_set():return

    def _write_status(self):
        value=self.snapshot();temporary=self.status_path.with_suffix('.tmp')
        with self.lock:value['sender_timing_samples']=list(self.timing_tail)
        try:
            temporary.write_text(json.dumps(value,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
            temporary.replace(self.status_path)
        except OSError as error:
            with self.lock:self.error='Status file: '+str(error)[:180]

    def _record_timing(self,value,*,take_ns,encode_ns,send_done_ns,wait_begin_ns,wait_end_ns,
                       previous_ack_ns,previous_ack_processed_ns,wait_had_inflight,service_cpu_ns):
        p=value.get('_publication')
        if p is None:return
        sample=dict(frame_id=value['frame_id'],result_ns=value['result_ns'],**p,take_ns=take_ns,
            encode_begin_ns=encode_ns,send_done_ns=send_done_ns,wait_begin_ns=wait_begin_ns,
            wait_end_ns=wait_end_ns,previous_ack_ns=previous_ack_ns,
            previous_ack_processed_ns=previous_ack_processed_ns,wait_had_inflight=wait_had_inflight,
            service_thread_cpu_ns=service_cpu_ns)
        stages=dict(result_to_offer=(p['offer_enter_ns']-value['result_ns'])/1e6,
            offer_prepare_and_lock=(p['offer_lock_ns']-p['offer_enter_ns'])/1e6,
            queue_to_take=(take_ns-p['queued_ns'])/1e6,
            take_to_encode=(encode_ns-take_ns)/1e6,
            encode_and_sendall=(send_done_ns-encode_ns)/1e6,
            result_to_encode=(encode_ns-value['result_ns'])/1e6,
            sender_service_wall=(send_done_ns-wait_end_ns)/1e6)
        sample['stages_ms']=stages
        with self.lock:
            sample['notified_ns']=p['notified_ns'];value['_publication_sample']=sample
            self.timing_tail.append(sample);self.timing_latest=sample
            if self.timing_worst is None or stages['result_to_encode']>self.timing_worst['stages_ms']['result_to_encode']:
                self.timing_worst=sample
            for key,elapsed in stages.items():
                v=self.timing_stats.setdefault(key,[0,0.,0.]);v[0]+=1;v[1]+=elapsed;v[2]=max(v[2],elapsed)

    def _unsent(self):
        with self.lock:return sum(self.counts[k] for k in ['no_peer','replaced','expired','disconnect_pending','close_pending'])

    def _take(self):
        with self.lock:
            value=self.pending;self.pending=None;self.wake.clear();return value

    def _failure(self,error):
        with self.lock:self.error=str(error)[:240];self.counts['errors']+=1

    def _hello(self):
        try:boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        except OSError:boot='unavailable'
        return dict(protocol='AIMO',version=1,session_id=self.session_id,mode_id=1,frame_wire_bytes=96,
            clock=dict(clock_id='cam2-monotonic:'+boot,timestamp_reference='camera_read_return',exposure_timestamp_valid=False),
            pixel=dict(type='raw_white_glint',coordinates='delivered_full_frame',image_size=[1920,1080],roi_xywh=self.roi,scale_xy=[1.,1.]),
            calibration_id='pending',ball_center_valid=False,angle_valid=False,alpha_unit='rad',
            transport=dict(ack_required=True,max_inflight=1,max_waiting=1,max_age_ms=self.max_age_ms,
                ack_timeout_ms=self.ack_timeout_ms,send_timestamp_reference='packet_encode_begin_not_USB_wire'),
            capture=self.descriptor)

    def _client(self,sock,peer):
        sock.settimeout(.1);sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,4096)
        inflight=None;sent_ns=None;confirmed=False;previous_ack_ns=previous_ack_processed_ns=None
        try:
            with self.lock:self.state='handshaking';self.peer=peer[0]
            self._status()
            sock.sendall(json_packet(HELLO,self._hello()))
            hello_deadline=time.monotonic()+2
            while not confirmed and not self.stop_event.is_set():
                if time.monotonic()>hello_deadline:raise TimeoutError('HELLO acknowledgement timeout')
                if not select.select([sock],[],[],.02)[0]:continue
                kind,body,_=recv_packet(sock)
                if kind!=ACK or len(body)!=ACK_BODY.size or ACK_BODY.unpack(body)!=(session_bytes(self.session_id),HELLO_ACK):
                    raise ValueError('Expected session HELLO acknowledgement')
                confirmed=True
            if not confirmed:return
            with self.lock:
                self.connected=True;self.state='connected';self.error=None;self.counts['connections']+=1
            self._status()
            last_heartbeat=last_status=time.monotonic()
            while not self.stop_event.is_set():
                now=time.monotonic()
                if now-last_status>=1:self._status();last_status=now
                if inflight is not None and time.monotonic_ns()-sent_ns>self.ack_timeout_ms*1e6:
                    raise TimeoutError('Receiver acknowledgement timeout')
                wait_begin_ns=time.monotonic_ns() if self.timing_capacity else 0
                wait_had_inflight=inflight is not None
                if self.wake_reader is not None:
                    # One wait wakes for data, ACK/SYNC, publication or stop;
                    # idle Event.wait must not postpone incoming clock probes.
                    timeout=min(.1,max(0.,1-(now-last_status)),max(0.,1-(now-last_heartbeat)))
                    if inflight is not None:
                        timeout=min(timeout,max(0.,(self.ack_timeout_ms*1e6-(time.monotonic_ns()-sent_ns))/1e9))
                    readable=select.select([sock,self.wake_reader],[],[],timeout)[0]
                    if self.wake_reader in readable:self._drain_socket()
                    if self.stop_event.is_set():break
                    peer_ready=sock in readable
                else:peer_ready=bool(select.select([sock],[],[],.01 if inflight is not None else 0)[0])
                wait_end_ns=time.monotonic_ns() if self.timing_capacity else 0
                service_cpu_begin=time.thread_time_ns() if self.timing_capacity else 0
                if peer_ready:
                    kind,body,received_ns=recv_packet(sock)
                    if kind==ACK:
                        if len(body)!=ACK_BODY.size or ACK_BODY.unpack(body)!=(session_bytes(self.session_id),inflight):
                            raise ValueError('Wrong session/frame acknowledgement')
                        with self.lock:
                            self.counts['acked']+=1;self.last_ack_rtt_ms=(received_ns-sent_ns)/1e6
                        previous_ack_ns=received_ns
                        previous_ack_processed_ns=time.monotonic_ns() if self.timing_capacity else None
                        inflight=None;sent_ns=None
                    elif kind==SYNC and len(body)==SYNC_BODY.size:
                        t0=SYNC_BODY.unpack(body)[0];t2=time.monotonic_ns()
                        sock.sendall(envelope(SYNC_REPLY,SYNC_REPLY_BODY.pack(t0,received_ns,t2)))
                    else:raise ValueError('Unsupported client command')
                if inflight is None:
                    value=self._take()
                    if value is not None:
                        take_ns=time.monotonic_ns() if self.timing_capacity else 0
                        now_ns=time.monotonic_ns()
                        if now_ns-value['read_ns']>self.max_age_ms*1e6:
                            with self.lock:self.counts['expired']+=1
                        else:
                            inflight=value['frame_id'];sent_ns=now_ns
                            sock.sendall(frame_packet(self.session_id,value,now_ns,self._unsent()))
                            if self.timing_capacity:
                                send_done_ns=time.monotonic_ns()
                                self._record_timing(value,take_ns=take_ns,encode_ns=now_ns,send_done_ns=send_done_ns,
                                    wait_begin_ns=wait_begin_ns,wait_end_ns=wait_end_ns,previous_ack_ns=previous_ack_ns,
                                    previous_ack_processed_ns=previous_ack_processed_ns,wait_had_inflight=wait_had_inflight,
                                    service_cpu_ns=time.thread_time_ns()-service_cpu_begin)
                            with self.sent_condition:
                                self.counts['sent']+=1;self.last_enqueued=value['frame_id']
                                self.sent_condition.notify_all()
                    elif self.wake_reader is None:self.wake.wait(.02)
                if time.monotonic()-last_heartbeat>=1:
                    status=self.snapshot();status.pop('latest',None)
                    sock.sendall(json_packet(HEARTBEAT,status));last_heartbeat=time.monotonic()
            # No extra frame is queued at shutdown. END reports final counters;
            # an unacknowledged in-flight frame remains explicitly unconfirmed.
            with self.sent_condition:
                if inflight is not None:self.counts['unconfirmed']+=1;inflight=None
                self.connected=False
                if self.pending is not None:self.counts['close_pending']+=1;self.pending=None
                self.sent_condition.notify_all()
            sock.sendall(json_packet(END,self.snapshot()))
            # A clock probe may have arrived concurrently with stop. Closing
            # with unread TCP input can reset the peer before END is consumed.
            # Half-close writes, then drain input for a bounded graceful exit.
            sock.shutdown(socket.SHUT_WR)
            drain_deadline=time.monotonic()+.1
            while time.monotonic()<drain_deadline:
                sock.settimeout(min(.025,max(.001,drain_deadline-time.monotonic())))
                try:
                    if not sock.recv(4096):break
                except socket.timeout:continue
        finally:
            with self.sent_condition:
                if inflight is not None:self.counts['unconfirmed']+=1
                self.connected=False;self.peer=None
                if self.pending is not None:self.counts['disconnect_pending']+=1;self.pending=None
                self.sent_condition.notify_all()
            sock.close()

    def _run(self):
        self.worker_tid=threading.get_native_id()
        listener=None;last_status=0.;priority=None
        try:
            # Called inside the socket owner: Linux nice applies to this TID
            # only. SDK, ISP, trace writers and the caller keep their settings.
            if self.enabled and self.worker_nice is not None:
                priority=NiceScope(self.worker_nice)
                self.worker_priority=priority.start()
            if not self.enabled:
                with self.lock:self.state='disabled'
                while not self.stop_event.wait(.2):
                    if time.monotonic()-last_status>=1:self._status();last_status=time.monotonic()
                return
            while not self.stop_event.is_set():
                if time.monotonic()-last_status>=1:self._status();last_status=time.monotonic()
                if listener is None:
                    try:
                        listener=socket.socket(socket.AF_INET,socket.SOCK_STREAM)
                        listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                        listener.bind((self.bind,self.port));listener.listen(1);listener.settimeout(.1)
                        with self.lock:self.state='listening'
                    except OSError as error:
                        self._failure(error)
                        if listener:listener.close();listener=None
                        with self.lock:self.state='retrying'
                        self.stop_event.wait(1);continue
                try:sock,peer=listener.accept()
                except socket.timeout:continue
                except OSError as error:
                    self._failure(error);listener.close();listener=None;continue
                try:self._client(sock,peer)
                except (OSError,EOFError,ValueError,TimeoutError) as error:self._failure(error)
                with self.lock:self.state='listening'
        except BaseException as error:
            self._failure(error)
            with self.lock:self.state='failed'
        finally:
            if listener:listener.close()
            if priority is not None:
                try:self.worker_priority=priority.finish()
                except BaseException as error:
                    self._failure(error)
                    with self.lock:self.state='failed'
            with self.sent_condition:
                if self.pending is not None:self.counts['close_pending']+=1;self.pending=None
                self.connected=False;self.peer=None;self.closed=True
                if self.state!='failed':self.state='closed'
                self.sent_condition.notify_all()
            self._status()

    def close(self):
        self.stop_event.set();self.wake.set();self._notify_socket()
        with self.sent_condition:self.sent_condition.notify_all()
        self.thread.join(1.5)
        if self.thread.is_alive():raise RuntimeError('Result sender failed to stop within bounded timeout')
        self.status_stop.set();self.status_event.set();self.status_thread.join(1.5)
        if self.status_thread.is_alive():raise RuntimeError('Result status writer failed to stop within bounded timeout')
        for name in ('wake_reader','wake_writer'):
            item=getattr(self,name)
            if item is not None:item.close();setattr(self,name,None)
        return self.snapshot()
