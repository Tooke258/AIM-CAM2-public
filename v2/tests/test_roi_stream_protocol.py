"""Wire framing, integrity, clock meaning and bounded queue behavior."""
from pathlib import Path
import socket
import sys
import threading
import unittest
import zlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from roi_stream_protocol import *


class ROIProtocolTests(unittest.TestCase):
    def test_fragmented_payload_and_multiple_messages(self):
        left,right=socket.socketpair();payload=bytes(range(256))*100
        def writer():
            send_message(left,FRAME,dict(index=0),payload);send_message(left,END,dict(done=True));left.close()
        worker=threading.Thread(target=writer);worker.start()
        try:
            kind,meta,data,clock=recv_message(right)
            self.assertEqual((kind,meta,data),(FRAME,dict(index=0),payload));self.assertGreaterEqual(clock['complete_ns'],clock['header_ns'])
            self.assertEqual(recv_message(right)[:3],(END,dict(done=True),bytearray()))
        finally:right.close();worker.join()

    def test_truncated_or_oversized_messages_rejected(self):
        for data,error in [(b'AIM',EOFError),(HEADER.pack(MAGIC,VERSION,FRAME,0,2,MAX_PAYLOAD+1),ValueError)]:
            left,right=socket.socketpair()
            try:
                left.sendall(data);left.shutdown(socket.SHUT_WR)
                with self.assertRaises(error):recv_message(right)
            finally:left.close();right.close()

    def test_crc_geometry_order_and_clock_validation(self):
        payload=b'123456';meta=dict(session_id='x',frame_id=2,width=3,height=2,source_size=[10,8],roi_xywh=[1,2,3,2],scale_xy=[1.,1.],encoding='nv21_y8',source_ns=5,ready_ns=6,send_ns=7,crc32=zlib.crc32(payload))
        validate_frame(meta,payload,1,'x')
        for wrong in [dict(meta,frame_id=1),dict(meta,roi_xywh=[9,2,3,2]),dict(meta,source_ns=10),dict(meta,crc32=0),dict(meta,session_id='y')]:
            with self.assertRaises(ValueError):validate_frame(wrong,payload,1,'x')

    def test_clock_offset_is_bounded_without_assuming_symmetry(self):
        # True board offset=1000, outbound=30, processing=7, inbound=70.
        sample=sync_estimate(100,1130,1137,207)
        self.assertEqual(sample['offset_low_ns'],930);self.assertEqual(sample['offset_high_ns'],1030)
        self.assertEqual(sample['network_rtt_ns'],100);self.assertEqual(sample['offset_mid_ns'],980)
        self.assertLessEqual(sample['offset_low_ns'],1000);self.assertGreaterEqual(sample['offset_high_ns'],1000)

    def test_queue_replaces_only_waiting_frame(self):
        slot=LatestFrame();slot.put('a');slot.put('b');self.assertEqual(slot.dropped,1)
        self.assertEqual(slot.take(),'b');slot.finish();self.assertIsNone(slot.take())
        slot=LatestFrame();slot.finish('camera stopped')
        with self.assertRaisesRegex(RuntimeError,'camera stopped'):slot.take()

    def test_source_cadence_is_separate_from_dropped_output_cadence(self):
        from receive_roi_stream import summarize
        rows=[dict(frame_id=i,source_ns=i*10000000,ready_ns=i*10000000+100,send_ns=i*10000000+200,received_complete_ns=i*10000000+400,payload_bytes=16,wire_bytes=32) for i in [0,2,4]]
        sender=dict(producer_frames=5,sent_frames=3,application_slot_dropped=2,schedule_missed=0,producer_rows=[dict(source_ns=i*10000000) for i in range(5)],sender_rows=[dict(send_ns=r['send_ns'],send_done_ns=r['send_ns']+100) for r in rows])
        calibration=dict(best=dict(offset_low_ns=0,offset_high_ns=0,offset_mid_ns=0,network_rtt_ns=0))
        result=summarize(rows,sender,calibration,calibration,40.)
        self.assertEqual(result['producer_rate_hz'],100.)
        self.assertEqual(result['receive_rate_hz'],50.)
        self.assertEqual(result['received_id_gaps'],2)


if __name__=='__main__':unittest.main()
