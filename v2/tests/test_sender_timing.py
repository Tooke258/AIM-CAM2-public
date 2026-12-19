"""Real localhost ACK gating and status I/O isolation; no hardware access."""
from pathlib import Path
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from glint_result_stream import ResultPublisher
from glint_result_protocol import (HELLO,FRAME,END,HELLO_ACK,recv_packet,decode_json,decode_frame,ack_packet,json_packet)


def wait_for(predicate):
    until=time.monotonic()+3
    while not predicate():
        if time.monotonic()>until:raise AssertionError('Timed out')
        time.sleep(.002)


def row(i):
    now=time.monotonic_ns()
    return dict(frame=i,pts=now-10000,done_ns=now,raw_glint_center=[966.,609.],
        state='FINE',current_association=True)


class SenderTimingTests(unittest.TestCase):
    def test_offer_wakes_sender_without_owning_publication_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as reserve:reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
            pub=ResultPublisher(dict(enabled=True,bind='127.0.0.1',port=port,wakeup_mode='socket',timing_capacity=64),Path(tmp)/'status.json',{})
            client=None;acquired=[];original=pub._notify_socket
            def checked():
                def contender():
                    success=pub.lock.acquire(timeout=.2);acquired.append(success)
                    if success:pub.lock.release()
                worker=threading.Thread(target=contender);worker.start();worker.join(.4)
                original()
            try:
                wait_for(lambda:pub.snapshot()['state']=='listening')
                client=socket.create_connection(('127.0.0.1',port),timeout=3)
                _,body,_=recv_packet(client);sid=decode_json(body)['session_id'];client.sendall(ack_packet(sid,HELLO_ACK))
                wait_for(lambda:pub.snapshot()['connected'])
                with patch.object(pub,'_notify_socket',side_effect=checked):pub.offer(row(0))
                self.assertEqual(acquired,[True]);self.assertEqual(recv_packet(client)[0],FRAME)
                client.sendall(ack_packet(sid,0));wait_for(lambda:pub.snapshot()['counters']['acked']==1)
                sample=pub.snapshot()['sender_timing']['latest']
                self.assertIsNotNone(sample['notified_ns'])
                self.assertNotIn('_publication_sample',pub.snapshot()['latest'])
                pub.close();self.assertEqual(recv_packet(client)[0],END)
            finally:
                pub.close()
                if client:client.close()

    def test_ack_gate_is_visible_and_ring_bounded_without_changing_wire(self):
        with tempfile.TemporaryDirectory() as tmp:
            with socket.socket() as reserve:reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
            pub=ResultPublisher(dict(enabled=True,bind='127.0.0.1',port=port,wakeup_mode='socket',timing_capacity=2),Path(tmp)/'status.json',{})
            client=closed=None
            try:
                wait_for(lambda:pub.snapshot()['state']=='listening')
                client=socket.create_connection(('127.0.0.1',port),timeout=3)
                _,body,_=recv_packet(client);sid=decode_json(body)['session_id'];client.sendall(ack_packet(sid,HELLO_ACK))
                wait_for(lambda:pub.snapshot()['connected'])
                pub.offer(row(0));kind,body,_=recv_packet(client);self.assertEqual(kind,FRAME)
                self.assertEqual(decode_frame(body,sid)['frame_id'],0)
                pub.offer(row(1));time.sleep(.025);client.sendall(ack_packet(sid,0))
                kind,body,_=recv_packet(client);self.assertEqual(kind,FRAME)
                self.assertEqual(decode_frame(body,sid)['frame_id'],1)
                client.sendall(ack_packet(sid,1))
                wait_for(lambda:pub.snapshot()['counters']['acked']==2)
                sample=pub.snapshot()['sender_timing']['latest']
                self.assertEqual(sample['frame_id'],1)
                self.assertLess(sample['queued_ns'],sample['previous_ack_ns'])
                self.assertLessEqual(sample['previous_ack_processed_ns'],sample['take_ns'])
                self.assertGreater(sample['stages_ms']['queue_to_take'],20.)
                for i in range(2,6):
                    pub.offer(row(i));kind,body,_=recv_packet(client);self.assertEqual(kind,FRAME)
                    self.assertEqual(decode_frame(body,sid)['frame_id'],i);client.sendall(ack_packet(sid,i))
                    wait_for(lambda:pub.snapshot()['counters']['acked']==i+1)
                self.assertEqual(len(pub.timing_tail),2)
                snap=pub.snapshot();self.assertEqual(snap['sender_timing']['stages']['result_to_encode']['n'],6)
                # Diagnostics in heartbeat/END must remain under the AIMO JSON limit.
                self.assertLess(len(json_packet(END,snap)),16384)
                closed=pub.close();kind,_,_=recv_packet(client);self.assertEqual(kind,END)
            finally:
                pub.close()
                if client:client.close()
            status=json.loads((Path(tmp)/'status.json').read_text())
            self.assertEqual(len(status['sender_timing_samples']),2);self.assertTrue(status['closed'])
            self.assertEqual(closed['counters']['errors'],0)
            self.assertFalse(pub.status_thread.is_alive())

    def test_blocked_status_writer_does_not_block_handshake_or_send(self):
        entered=threading.Event();release=threading.Event();real=ResultPublisher._write_status
        def blocked(owner):entered.set();release.wait(3);real(owner)
        with tempfile.TemporaryDirectory() as tmp,patch.object(ResultPublisher,'_write_status',blocked):
            with socket.socket() as reserve:reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
            pub=ResultPublisher(dict(enabled=True,bind='127.0.0.1',port=port,wakeup_mode='socket'),Path(tmp)/'status.json',{})
            try:
                self.assertTrue(entered.wait(1));wait_for(lambda:pub.snapshot()['state']=='listening')
                with socket.create_connection(('127.0.0.1',port),timeout=2) as client:
                    kind,body,_=recv_packet(client);self.assertEqual(kind,HELLO)
                    sid=decode_json(body)['session_id'];client.sendall(ack_packet(sid,HELLO_ACK))
                    wait_for(lambda:pub.snapshot()['connected']);pub.offer(row(0))
                    kind,body,_=recv_packet(client);self.assertEqual(kind,FRAME)
                    client.sendall(ack_packet(sid,0));wait_for(lambda:pub.snapshot()['counters']['acked']==1)
                    release.set();pub.close();self.assertEqual(recv_packet(client)[0],END)
            finally:release.set();pub.close()

    def test_invalid_capacity_does_not_start_threads(self):
        for capacity in (-1,True,513,'64'):
            with self.subTest(capacity=capacity),self.assertRaises(ValueError):
                ResultPublisher(dict(timing_capacity=capacity),'unused.json',{})


if __name__=='__main__':unittest.main()
