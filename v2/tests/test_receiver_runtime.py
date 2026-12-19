"""Local-only fault injection: slow compute/disk must not delay wire ACKs."""
from pathlib import Path
import json
import socket
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from glint_result_protocol import (ACK,FRAME,HELLO,END,SYNC,SYNC_REPLY,HELLO_ACK,
    SYNC_BODY,SYNC_REPLY_BODY,ACK_BODY,json_packet,envelope,frame_packet,observation,recv_packet)
from result_receiver_runtime import LatestResultRuntime,RotatingEventLog
from receive_glint_service import ReceiverConnection


def wait_for(predicate,seconds=3.):
    until=time.monotonic()+seconds
    while not predicate():
        if time.monotonic()>until:raise AssertionError('Timed out')
        time.sleep(.002)


def hello(sid):
    return dict(event='hello',metadata=dict(session_id=sid,clock=dict(clock_id='test-monotonic'),
        calibration_id='pending',pixel=dict(roi_xywh=[300,500,1450,160])))


def frame(sid,index):
    now=time.monotonic_ns()
    return dict(event='frame',session_id=sid,frame_id=index,read_ns=now-3_000_000,
        result_ns=now-1_000_000,send_ns=now-500_000,receiver_ns=now,
        observation_type='raw_white_glint',pixel=[966.,609.],state='FINE',current_association=True,
        target_locked=True,prediction_used=False,detector_confidence=.8,application_sequence_gap=0,
        clock_exchange_age_ms=1.,estimated_read_receive_age_ms=[2.,4.],clock_offset_interval_ns=[0,0])


class RuntimeTests(unittest.TestCase):
    def test_inline_processor_publishes_before_callback_returns_without_worker(self):
        runtime=LatestResultRuntime(compute_mode='inline',processor=lambda f,h:dict(candidate_available=True,candidate_position_mm=7.))
        sid=str(uuid.uuid4());runtime.submit(hello(sid));f=frame(sid,0)
        try:
            runtime.submit(f);snap=runtime.snapshot(now_ns=f['receiver_ns']+10_000_000)
            self.assertIsNone(runtime.thread);self.assertEqual(snap['counts']['processed'],1)
            self.assertTrue(snap['position_candidate_usable']);self.assertEqual(snap['active_inline'],0)
            self.assertFalse(snap['pending']);self.assertEqual(snap['compute_mode'],'inline')
        finally:runtime.close()

    def test_inline_close_waits_for_active_owner_before_closing_log(self):
        entered=threading.Event();release=threading.Event();errors=[]
        def process(f,h):entered.set();release.wait(2);return {}
        runtime=LatestResultRuntime(compute_mode='inline',processor=process)
        sid=str(uuid.uuid4());runtime.submit(hello(sid))
        producer=threading.Thread(target=lambda:runtime.submit(frame(sid,0)));producer.start()
        self.assertTrue(entered.wait(1))
        def close():
            try:runtime.close()
            except BaseException as error:errors.append(error)
        closer=threading.Thread(target=close);closer.start()
        try:
            wait_for(lambda:runtime.stopping);self.assertFalse(runtime.snapshot()['closed'])
        finally:release.set();producer.join(2);closer.join(2)
        self.assertEqual(errors,[]);self.assertTrue(runtime.snapshot()['closed'])
        self.assertFalse(producer.is_alive());self.assertFalse(closer.is_alive())

    def test_reconnect_accepts_new_session_and_frame_zero(self):
        runtime=LatestResultRuntime();errors=[];sids=[str(uuid.uuid4()),str(uuid.uuid4())]
        release=threading.Event();listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(2)
        def server():
            try:
                with listener:
                    for sid in sids:
                        with listener.accept()[0] as sock:
                            sock.settimeout(3)
                            h=hello(sid)['metadata']|dict(protocol='AIMO',version=1,mode_id=1,frame_wire_bytes=96,
                                transport=dict(max_age_ms=100),pixel=dict(image_size=[1920,1080]))
                            sock.sendall(json_packet(HELLO,h));self.assertEqual(recv_packet(sock)[0],ACK)
                            now=time.monotonic_ns()
                            value=observation(dict(frame=0,pts=now-1000,done_ns=now,raw_glint_center=[966.,609.],state='FINE',current_association=True))
                            sock.sendall(frame_packet(sid,value,time.monotonic_ns(),0))
                            while True:
                                kind,body,t1=recv_packet(sock)
                                if kind==SYNC:
                                    sock.sendall(envelope(SYNC_REPLY,SYNC_REPLY_BODY.pack(SYNC_BODY.unpack(body)[0],t1,time.monotonic_ns())))
                                else:self.assertEqual(kind,ACK);break
                            if sid==sids[-1]:self.assertTrue(release.wait(3))
                            sock.sendall(json_packet(END,dict(session_id=sid)))
            except BaseException as error:errors.append(error)
        thread=threading.Thread(target=server);thread.start()
        connection=ReceiverConnection(runtime,'127.0.0.1',listener.getsockname()[1],reconnect=True)
        try:
            wait_for(lambda:runtime.snapshot()['latest'] is not None and runtime.snapshot()['latest']['session_id']==sids[-1])
            snap=runtime.snapshot();self.assertEqual(snap['counts']['connections'],2)
            self.assertEqual(snap['counts']['received_frames'],2);self.assertEqual(snap['latest']['frame_id'],0)
        finally:release.set();thread.join(4);connection.close();runtime.close()
        self.assertEqual(errors,[]);self.assertFalse(thread.is_alive())

    @unittest.skipUnless(os.name=='posix','POSIX SIGTERM lifecycle')
    def test_cli_sigterm_drains_and_writes_final_without_hardware(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Reserve a local port without listening: no external host is contacted.
            with socket.socket() as reserve:
                reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
                run=Path(tmp)/'run'
                process=subprocess.Popen([sys.executable,str(Path(__file__).resolve().parents[1]/'tools/receive_glint_service.py'),
                    '--host','127.0.0.1','--port',str(port),'--run-dir',str(run)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                try:
                    wait_for(lambda:(run/'status.json').exists())
                    process.send_signal(signal.SIGTERM);stdout,stderr=process.communicate(timeout=5)
                    self.assertEqual(process.returncode,0,stderr.decode())
                    final=json.loads((run/'final.json').read_text())
                    self.assertTrue(final['closed']);self.assertTrue(final['log']['closed'])
                    self.assertFalse(final['connected']);self.assertFalse(final['current_observation_usable'])
                finally:
                    if process.poll() is None:process.kill();process.communicate()

    def test_network_ack_continues_while_compute_is_blocked(self):
        entered=threading.Event();release=threading.Event();all_acked=threading.Event();end=threading.Event()
        calls=[];errors=[];sid=str(uuid.uuid4())
        def process(f,h):
            calls.append(f['frame_id'])
            if f['frame_id']==0:entered.set();release.wait(3)
            return dict(candidate_available=True,candidate_position_mm=7.)
        runtime=LatestResultRuntime(processor=process)
        listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1)
        def server():
            try:
                with listener,listener.accept()[0] as sock:
                    sock.settimeout(3)
                    h=hello(sid)['metadata']|dict(protocol='AIMO',version=1,mode_id=1,frame_wire_bytes=96,
                        transport=dict(max_age_ms=100),pixel=dict(image_size=[1920,1080]))
                    sock.sendall(json_packet(HELLO,h));kind,body,_=recv_packet(sock)
                    assert kind==ACK and ACK_BODY.unpack(body)[1]==HELLO_ACK
                    for i in range(40):
                        now=time.monotonic_ns()
                        value=observation(dict(frame=i,pts=now-1000,done_ns=now,raw_glint_center=[966.,609.],
                            state='FINE',current_association=True))
                        sock.sendall(frame_packet(sid,value,time.monotonic_ns(),0))
                        while True:
                            kind,body,t1=recv_packet(sock)
                            if kind==SYNC:
                                t0=SYNC_BODY.unpack(body)[0]
                                sock.sendall(envelope(SYNC_REPLY,SYNC_REPLY_BODY.pack(t0,t1,time.monotonic_ns())))
                            else:
                                assert kind==ACK and ACK_BODY.unpack(body)[1]==i;break
                        if i==0:assert entered.wait(2)
                    all_acked.set();assert end.wait(3)
                    sock.sendall(json_packet(END,dict(session_id=sid)))
            except BaseException as error:errors.append(error)
        worker=threading.Thread(target=server);worker.start()
        connection=ReceiverConnection(runtime,'127.0.0.1',listener.getsockname()[1],reconnect=False)
        try:
            self.assertTrue(all_acked.wait(3),'ACKs were blocked by computation')
            # ACK precedes the callback counter; the server may wake first.
            wait_for(lambda:runtime.snapshot()['counts']['received_frames']==40)
            snap=runtime.snapshot();self.assertEqual(snap['counts']['received_frames'],40)
            self.assertEqual(snap['counts']['sequence_gaps'],0)
            self.assertEqual(snap['counts']['compute_replaced'],38)
            release.set();wait_for(lambda:runtime.snapshot()['counts']['processed']==2)
            self.assertEqual(calls,[0,39]);self.assertEqual(runtime.snapshot()['latest']['frame_id'],39)
            self.assertEqual(runtime.snapshot()['timings']['pc_compute']['n'],2)
        finally:
            release.set();end.set();worker.join(4);connection.close();runtime.close()
        self.assertFalse(worker.is_alive());self.assertEqual(errors,[])

    def test_age_repeated_reads_and_disconnect_invalidate_without_new_frames(self):
        sid=str(uuid.uuid4());runtime=LatestResultRuntime();runtime.submit(hello(sid));f=frame(sid,5)
        try:
            runtime.submit(f);wait_for(lambda:runtime.snapshot()['counts']['processed']==1)
            a=runtime.snapshot(now_ns=f['receiver_ns']+10_000_000)
            self.assertTrue(a['current_observation_usable']);self.assertFalse(a['position_candidate_usable'])
            b=runtime.snapshot(now_ns=f['receiver_ns']+110_000_000)
            self.assertFalse(b['current_observation_usable'])
            self.assertEqual(a['latest']['frame_id'],b['latest']['frame_id'])
            self.assertEqual(b['estimated_observation_age_ms'],[112.,114.])
            runtime.disconnect('unplugged')
            self.assertFalse(runtime.snapshot(now_ns=f['receiver_ns']+10_000_000)['current_observation_usable'])
        finally:runtime.close()

    def test_new_session_rejects_inflight_old_result_and_resets_cached_state(self):
        entered=threading.Event();release=threading.Event()
        def process(f,h):entered.set();release.wait(2);return {}
        runtime=LatestResultRuntime(processor=process)
        try:
            old,new=str(uuid.uuid4()),str(uuid.uuid4())
            runtime.submit(hello(old));runtime.submit(frame(old,100));self.assertTrue(entered.wait(1))
            runtime.submit(hello(new));self.assertIsNone(runtime.snapshot()['latest'])
            runtime.submit(frame(new,0));release.set()
            wait_for(lambda:runtime.snapshot()['counts']['processed']==1)
            self.assertEqual(runtime.snapshot()['latest']['session_id'],new)
            self.assertEqual(runtime.snapshot()['counts']['old_session_discarded'],1)
        finally:release.set();runtime.close()

    def test_compute_failure_is_visible_and_cannot_reuse_previous_valid_state(self):
        def fail(f,h):raise ValueError('bad geometry')
        runtime=LatestResultRuntime(processor=fail);sid=str(uuid.uuid4())
        try:
            runtime.submit(hello(sid));runtime.submit(frame(sid,0))
            wait_for(lambda:runtime.snapshot()['counts']['processing_errors']==1)
            snap=runtime.snapshot();self.assertFalse(snap['current_observation_usable'])
            self.assertIn('bad geometry',snap['processing_error'])
        finally:runtime.close()

    def test_known_missing_frame_invalidates_cached_good_result_before_compute_finishes(self):
        entered=threading.Event();release=threading.Event()
        def process(f,h):
            if f['frame_id']==1:entered.set();release.wait(2)
            return {}
        runtime=LatestResultRuntime(processor=process);sid=str(uuid.uuid4());runtime.submit(hello(sid))
        try:
            f=frame(sid,0);runtime.submit(f);wait_for(lambda:runtime.snapshot()['counts']['processed']==1)
            self.assertTrue(runtime.snapshot(now_ns=f['receiver_ns']+10_000_000)['current_observation_usable'])
            runtime.submit(frame(sid,1)|dict(pixel=None,target_locked=False,current_association=False,state='LOST'))
            self.assertTrue(entered.wait(1));snap=runtime.snapshot(now_ns=f['receiver_ns']+10_000_000)
            self.assertEqual(snap['latest']['frame_id'],0);self.assertEqual(snap['last_received_frame_id'],1)
            self.assertTrue(snap['newer_observation_pending']);self.assertFalse(snap['current_observation_usable'])
        finally:release.set();runtime.close()

    def test_unknown_clock_prediction_and_unlocked_are_not_current_usable(self):
        runtime=LatestResultRuntime();sid=str(uuid.uuid4());runtime.submit(hello(sid))
        try:
            for i,extra in enumerate([dict(estimated_read_receive_age_ms=None),dict(prediction_used=True),dict(target_locked=False)]):
                runtime.submit(frame(sid,i)|extra)
                wait_for(lambda:runtime.snapshot()['counts']['processed']==i+1)
                self.assertFalse(runtime.snapshot()['current_observation_usable'])
        finally:runtime.close()


class LogTests(unittest.TestCase):
    def test_stalled_log_has_bounded_queue_and_explicit_drops(self):
        entered=threading.Event();release=threading.Event();real_dumps=json.dumps
        def slow(value,*args,**kw):
            if threading.current_thread().name=='aim-receiver-log' and value.get('block'):
                entered.set();release.wait(3)
            return real_dumps(value,*args,**kw)
        with tempfile.TemporaryDirectory() as tmp,patch('result_receiver_runtime.json.dumps',side_effect=slow):
            log=RotatingEventLog(Path(tmp)/'logs',capacity=2)
            try:
                log.offer(dict(block=True));self.assertTrue(entered.wait(1))
                for i in range(100):log.offer(dict(index=i))
                snap=log.snapshot();self.assertEqual(snap['high_water'],2);self.assertEqual(snap['dropped'],98)
            finally:release.set();result=log.close()
            self.assertEqual(result['written'],3);self.assertIsNone(result['error'])

    def test_rotation_limits_size_and_file_count_and_never_overwrites_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'logs';log=RotatingEventLog(path,capacity=256,max_bytes=128,max_files=3)
            for i in range(100):log.offer(dict(index=i,text='x'*20))
            result=log.close();files=sorted(path.glob('*.jsonl'))
            self.assertEqual(len(files),3);self.assertTrue(all(p.stat().st_size<=128 for p in files))
            self.assertEqual(result['written'],100)
            with self.assertRaises(FileExistsError):RotatingEventLog(path)
            values=[json.loads(line) for p in files for line in p.read_text().splitlines()]
            self.assertEqual(values[-1]['index'],99)

    def test_log_serialization_error_is_reported_without_killing_receiver(self):
        with tempfile.TemporaryDirectory() as tmp:
            log=RotatingEventLog(Path(tmp)/'logs');runtime=LatestResultRuntime(event_log=log)
            try:
                log.offer(dict(bad=float('nan')))
                wait_for(lambda:log.snapshot()['error'] is not None)
                sid=str(uuid.uuid4());runtime.submit(hello(sid));runtime.submit(frame(sid,0))
                wait_for(lambda:runtime.snapshot()['counts']['processed']==1)
                self.assertIsNotNone(runtime.snapshot()['log']['error'])
            finally:runtime.close()


if __name__=='__main__':unittest.main()
