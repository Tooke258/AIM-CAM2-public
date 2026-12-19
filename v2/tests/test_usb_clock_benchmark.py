from pathlib import Path
import sys,socket,threading,time,unittest,uuid
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_usb_clock import receive
from usb_clock_analysis import affine_model,mapped_ages,verify_exchange
from glint_result_protocol import (HELLO,FRAME,END,ACK,SYNC,SYNC_REPLY,HELLO_ACK,SYNC_BODY,SYNC_REPLY_BODY,
    recv_packet,json_packet,envelope,observation,frame_packet)

class ClockBenchmarkTests(unittest.TestCase):
    def exercise(self,bad_reply=False):
        listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1)
        session=str(uuid.uuid4());errors=[]
        def server():
            try:
                with listener,listener.accept()[0] as sock:
                    sock.settimeout(3)
                    hello=dict(protocol='AIMO',version=1,mode_id=1,frame_wire_bytes=96,session_id=session,
                        pixel=dict(image_size=[1920,1080]),clock=dict(timestamp_reference='test'))
                    sock.sendall(json_packet(HELLO,hello));kind,_,_=recv_packet(sock);assert kind==ACK
                    kind,body,t1=recv_packet(sock);assert kind==SYNC;t0=SYNC_BODY.unpack(body)[0]
                    t2=time.monotonic_ns();sock.sendall(envelope(SYNC_REPLY,SYNC_REPLY_BODY.pack(t0+int(bad_reply),t1,t2)))
                    if bad_reply:return
                    value=observation(dict(frame=0,pts=t1,done_ns=t2,raw_glint_center=None,coarse_center=None,state='LOST'))
                    sock.sendall(frame_packet(session,value,time.monotonic_ns(),0));kind,_,_=recv_packet(sock);assert kind==ACK
                    sock.sendall(json_packet(END,dict(session_id=session)))
            except BaseException as error:errors.append(error)
        worker=threading.Thread(target=server);worker.start();rows=[]
        try:
            with socket.create_connection(listener.getsockname(),timeout=3) as sock:
                result=receive(sock,3,rows.append,lambda _:None,burst_count=1)
        finally:worker.join(4)
        self.assertFalse(worker.is_alive());self.assertEqual(errors,[])
        return rows,result
    def test_raw_exchange_and_frame_timestamps_survive_real_socket(self):
        rows,result=self.exercise();exchange=next(r for r in rows if r['event']=='clock_exchange')
        self.assertLessEqual(exchange['offset_low_ns'],0);self.assertGreaterEqual(exchange['offset_high_ns'],0)
        self.assertEqual(exchange['network_rtt_ns'],exchange['host_round_trip_ns']-exchange['device_service_ns'])
        self.assertTrue(all(type(exchange[k]) is int for k in ['t0_host_ns','t1_device_ns','t2_device_ns','t3_host_ns']))
        self.assertEqual(result['frames'],1);self.assertEqual(result['clock_exchanges'],1);self.assertTrue(result['clean_end'])
        frame=next(r for r in rows if r['event']=='frame');self.assertFalse(frame['exposure_timestamp_valid'])
    def test_mismatched_reply_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unexpected SYNC reply'):self.exercise(True)

class ClockAnalysisTests(unittest.TestCase):
    def exchange(self,t,offset,forward=100000,backward=300000):
        from glint_result_protocol import clock_offset_bounds
        t0=100_000_000_000+int(t*1e9);t1=t0+offset+forward;t2=t1+20000;t3=t0+forward+20000+backward
        return dict(event='clock_exchange',index=int(t),t0_host_ns=t0,t1_device_ns=t1,t2_device_ns=t2,t3_host_ns=t3,**clock_offset_bounds(t0,t1,t2,t3))
    def test_known_drift_inside_all_sample_affine_constraints(self):
        rows=[self.exchange(t,2_000_000+int(t*2500)) for t in (0,10,30,60,90)]
        model=affine_model(rows);self.assertTrue(model['feasible'])
        self.assertLessEqual(model['drift_ppm_range'][0],2.5);self.assertGreaterEqual(model['drift_ppm_range'][1],2.5)
        self.assertLess(model['max_constraint_violation_ns'],1)
    def test_inconsistent_intervals_are_not_silently_discarded(self):
        rows=[self.exchange(t,offset,0,0) for t,offset in [(0,0),(1,1_000_000),(2,0)]]
        self.assertFalse(affine_model(rows)['feasible'])
    def test_age_mapping_uses_past_samples_and_keeps_negative_uncertainty(self):
        e=self.exchange(0,2_000_000);h=e['t3_host_ns']+10_000_000
        frame=dict(event='frame',frame_id=0,receiver_ns=h,read_ns=h+2_000_000, result_ns=h+2_000_000,send_ns=h+2_000_000)
        self.assertEqual(mapped_ages([frame,e]),[])
        value=mapped_ages([e,frame],drift_budget_ppm=0)[0]['send_receive_ms']
        self.assertLess(value[0],0);self.assertGreater(value[1],0)
        frame['receiver_ns']=e['t3_host_ns']+6_000_000_000
        self.assertEqual(mapped_ages([e,frame]),[])
    def test_modified_raw_timestamp_is_rejected(self):
        e=self.exchange(0,1000);e['t2_device_ns']+=1
        with self.assertRaises(ValueError):verify_exchange(e)

if __name__=='__main__':unittest.main()
