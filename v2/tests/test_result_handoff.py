"""Real framed TCP: local handoff cannot wait for ACK or lose a pending frame."""
from pathlib import Path
import socket,sys,tempfile,threading,time,unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from glint_result_stream import ResultPublisher
import glint_result_stream as stream
from glint_result_protocol import HELLO,FRAME,END,HELLO_ACK,SYNC,SYNC_REPLY,SYNC_BODY,SYNC_REPLY_BODY,recv_packet,decode_json,decode_frame,ack_packet,envelope

def wait_for(predicate,seconds=2):
    end=time.monotonic()+seconds
    while not predicate():
        if time.monotonic()>end:raise AssertionError('Condition timed out')
        time.sleep(.001)

def row(i):
    now=time.monotonic_ns()
    return dict(frame=i,pts=now-1000,done_ns=now,raw_glint_center=[470.,570.],
                current_association=True,state='FINE',lock_reason='current_glint')

class HandoffTests(unittest.TestCase):
    wakeup_mode='event'
    def test_disabled_default_does_not_wait(self):
        with tempfile.TemporaryDirectory() as tmp:
            pub=ResultPublisher(dict(enabled=False),Path(tmp)/'status.json',{})
            try:
                pub.offer(row(0));self.assertEqual(pub.snapshot()['handoff']['waits'],0)
                self.assertEqual(pub.snapshot()['handoff']['requested_ms'],0)
            finally:pub.close()

    def test_invalid_budget_rejected_before_start(self):
        for budget in (-1,3,True,float('nan'),float('inf')):
            with self.subTest(budget=budget),self.assertRaises(ValueError):
                ResultPublisher(dict(handoff_ms=budget),'unused.json',{})

    def test_handoff_returns_without_ack_and_timeout_preserves_pending_packet(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as reserve:reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
            pub=ResultPublisher(dict(enabled=True,bind='127.0.0.1',port=port,handoff_ms=2,wakeup_mode=self.wakeup_mode),Path(tmp)/'status.json',{})
            allow_ack=threading.Event();first=threading.Event();received=[];errors=[]
            def client():
                try:
                    wait_for(lambda:pub.snapshot()['state']=='listening')
                    with socket.create_connection(('127.0.0.1',port),timeout=2) as s:
                        kind,body,_=recv_packet(s);assert kind==HELLO
                        sid=decode_json(body)['session_id'];s.sendall(ack_packet(sid,HELLO_ACK))
                        last=-1
                        while True:
                            kind,body,_=recv_packet(s)
                            if kind==END:break
                            if kind!=FRAME:continue
                            packet=decode_frame(body,sid,last);last=packet['frame_id'];received.append(packet)
                            if last==0:
                                first.set()
                                if not allow_ack.wait(2):raise TimeoutError('Test ACK barrier')
                            s.sendall(ack_packet(sid,last))
                except BaseException as error:errors.append(error)
            thread=threading.Thread(target=client);thread.start()
            try:
                wait_for(lambda:pub.snapshot()['connected'])
                pub.offer(row(0))
                self.assertTrue(first.wait(1))
                self.assertEqual(pub.snapshot()['counters']['acked'],0)
                pub.offer(row(1))
                self.assertGreaterEqual(pub.snapshot()['handoff']['timeouts'],1)
                with pub.lock:self.assertEqual(pub.pending['frame_id'],1)
                allow_ack.set();wait_for(lambda:pub.snapshot()['counters']['acked']==2)
            finally:
                allow_ack.set();result=pub.close();thread.join(2)
            self.assertFalse(thread.is_alive());self.assertFalse(errors,errors)
            self.assertIsNone(pub.wake_reader);self.assertIsNone(pub.wake_writer)
            self.assertEqual([p['frame_id'] for p in received],[0,1])
            self.assertEqual([p['pixel'] for p in received],[[470.,570.]]*2)
            self.assertEqual(result['counters']['replaced'],0)
            self.assertEqual(result['counters']['errors'],0)
            self.assertEqual(result['handoff']['waits'],2)
            self.assertEqual(sum(result['handoff'][k] for k in ('completed','timeouts','interrupted')),2)
            self.assertTrue(all(p['read_ns']<=p['result_ns']<=p['send_ns'] for p in received))

class SocketHandoffTests(HandoffTests):
    wakeup_mode='socket'

    def test_idle_socket_wait_services_sync_without_event_polling(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as reserve:reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
            pub=ResultPublisher(dict(enabled=True,bind='127.0.0.1',port=port,wakeup_mode='socket'),Path(tmp)/'status.json',{})
            def forbidden_event_wait(*args):raise AssertionError('Socket mode used Event polling')
            pub.wake.wait=forbidden_event_wait
            try:
                wait_for(lambda:pub.snapshot()['state']=='listening')
                with socket.create_connection(('127.0.0.1',port),timeout=2) as s:
                    kind,body,_=recv_packet(s);self.assertEqual(kind,HELLO)
                    sid=decode_json(body)['session_id'];s.sendall(ack_packet(sid,HELLO_ACK))
                    t0=time.monotonic_ns();s.sendall(envelope(SYNC,SYNC_BODY.pack(t0)))
                    kind,body,_=recv_packet(s);self.assertEqual(kind,SYNC_REPLY)
                    echoed,t1,t2=SYNC_REPLY_BODY.unpack(body);self.assertEqual(echoed,t0);self.assertLessEqual(t1,t2)
                    status=pub.close();kind,_,_=recv_packet(s);self.assertEqual(kind,END)
            finally:pub.close()
            self.assertEqual(status['counters']['errors'],0)
            self.assertIsNone(pub.wake_reader);self.assertIsNone(pub.wake_writer)

    def test_end_survives_an_unread_clock_probe_at_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as reserve:reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
            pub=ResultPublisher(dict(enabled=True,bind='127.0.0.1',port=port,wakeup_mode='socket'),Path(tmp)/'status.json',{})
            at_wait=threading.Event();release=threading.Event();real_select=stream.select.select
            def delayed_select(readers,*args):
                if pub.wake_reader in readers:
                    at_wait.set();release.wait(2)
                return real_select(readers,*args)
            try:
                wait_for(lambda:pub.snapshot()['state']=='listening')
                with patch.object(stream.select,'select',side_effect=delayed_select),socket.create_connection(('127.0.0.1',port),timeout=2) as s:
                    kind,body,_=recv_packet(s);self.assertEqual(kind,HELLO)
                    sid=decode_json(body)['session_id'];s.sendall(ack_packet(sid,HELLO_ACK))
                    self.assertTrue(at_wait.wait(1))
                    s.sendall(envelope(SYNC,SYNC_BODY.pack(time.monotonic_ns())))
                    pub.stop_event.set();release.set()
                    status=pub.close()
                    kind,body,_=recv_packet(s);self.assertEqual(kind,END)
                    self.assertTrue(decode_json(body)['closed'] is False)
                    self.assertEqual(status['counters']['errors'],0)
            finally:release.set();pub.close()

if __name__=='__main__':unittest.main()
