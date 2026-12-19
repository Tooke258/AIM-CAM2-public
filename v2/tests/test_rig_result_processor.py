from pathlib import Path
import json
import sys
import tempfile
import time
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from rig_result_processor import ControllerSnapshotTail,RigResultProcessor


def wait_for(predicate):
    until=time.monotonic()+2
    while not predicate():
        if time.monotonic()>until:raise AssertionError('Timed out')
        time.sleep(.003)


class ControllerReaderTests(unittest.TestCase):
    def test_partial_lines_bounded_history_and_truncation_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'controller.jsonl';path.write_text('')
            reader=ControllerSnapshotTail(path,capacity=3)
            try:
                with path.open('a') as f:
                    for i in range(5):f.write(json.dumps(dict(pc_receive_ns=time.monotonic_ns(),angle_rad=i))+'\n')
                    f.write('{"pc_receive_ns":')
                wait_for(lambda:reader.snapshot()[1]['accepted']==5)
                values,health=reader.snapshot();self.assertEqual(len(values),3);self.assertEqual(values[-1]['angle_rad'],4)
                with path.open('a') as f:f.write(str(time.monotonic_ns())+',"angle_rad":6}\n')
                wait_for(lambda:reader.snapshot()[1]['accepted']==6)
                path.write_text(json.dumps(dict(pc_receive_ns=time.monotonic_ns(),angle_rad=7))+'\n')
                # Epoch invalidation precedes parsing the replacement line.
                wait_for(lambda:reader.snapshot()[1]['epoch']==1 and reader.snapshot()[1]['accepted']==7)
                values,_=reader.snapshot();self.assertEqual([s['angle_rad'] for s in values],[7])
            finally:reader.close()

    def test_tick_conversion_requires_explicit_frequency(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'controller.jsonl';now=time.monotonic_ns()
            path.write_text(json.dumps(dict(receive_ticks=now//100,angle_rad=0))+'\n')
            reader=ControllerSnapshotTail(path,stopwatch_frequency=10_000_000)
            try:
                wait_for(lambda:reader.snapshot()[1]['accepted']==1)
                self.assertEqual(reader.snapshot()[0][0]['pc_receive_ns'],now//100*100)
            finally:reader.close()


class RigProcessorTests(unittest.TestCase):
    def test_existing_geometry_is_used_without_promoting_calibration_and_epoch_reset_invalidates(self):
        class Controller:
            epoch=0
            def snapshot(self):return [dict(pc_receive_ns=895_000_000,angle_rad=-.037,enabled=True,feedback_ok=True,fault=0)],dict(epoch=self.epoch)
        root=Path(__file__).resolve().parents[1]/'configs';controller=Controller()
        processor=RigResultProcessor(root/'cam2-bearing-brown4-baseline-20261129.json',
            root/'cboard-horizontal-reference-20261203.json',root/'tv-aim-static-candidate-20261203.json',
            controller,reference_epoch_confirmed=True)
        frame=dict(frame_id=1,read_ns=1_000_000_000,pixel=[966,609],current_association=True,
            prediction_used=False,clock_offset_interval_ns=[99_000_000,101_000_000])
        value=processor(frame,{})
        self.assertTrue(value['candidate_available']);self.assertFalse(value['metric_valid'])
        self.assertFalse(value['ball_center_valid']);self.assertEqual(len(value['config_sha256']),4)
        controller.epoch=1;self.assertFalse(processor(frame,{})['candidate_available'])


if __name__=='__main__':unittest.main()
