from pathlib import Path
import copy
import json
import math
import socket
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from urllib.request import urlopen, Request
from urllib.error import HTTPError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bootstrap import ROOT
from controller import ControllerBuffer, PosixStatusPort, parse_status, JsonlSource
from math_core import ScalarBearing, ScalarGeometry, load
from service import JetsonService, defaults, read_config
from app import make_server
from verify_offline import verify
from glint_result_protocol import recv_packet


def wait(predicate, seconds=5):
    end=time.monotonic()+seconds
    while time.monotonic()<end:
        value=predicate()
        if value:return value
        time.sleep(.02)
    raise AssertionError('Condition timed out')


class OfflineTests(unittest.TestCase):
    def test_frozen_real_capture_vectors(self):
        self.assertTrue(verify()['passed'])

    def test_bearing_invalid_pixel_and_geometry_parallel_ray(self):
        b=ScalarBearing(load(ROOT/'configs/cam2-bearing-brown4-baseline-20261129.json'))
        for value in [None,[-1,1],[1,1080],[math.nan,1],[1]]:
            self.assertFalse(b.estimate(value)['estimate_available'])
        g=ScalarGeometry(ROOT/'configs/tv-aim-static-candidate-20261203.json')
        self.assertFalse(g.solve(0,0,timestamp_ns=1,clock_id='test')['candidate_available'])

    def test_controller_epoch_regression_and_invalid_clock(self):
        b=ControllerBuffer();base=dict(pc_receive_ns=100,angle_rad=-.037,enabled=True,feedback_ok=True,fault=0,source_epoch='a')
        self.assertTrue(b.add(base,now_ns=100))
        self.assertTrue(b.add(base|dict(pc_receive_ns=101,source_epoch='b'),now_ns=101))
        self.assertEqual(b.snapshot()[1]['epoch'],1)
        self.assertEqual(len(b.snapshot()[0]),1)
        self.assertTrue(b.add(base|dict(pc_receive_ns=99,source_epoch='b'),now_ns=101))
        self.assertEqual(b.snapshot()[1]['epoch'],2)
        self.assertFalse(b.add(base|dict(pc_receive_ns=9_000_000),now_ns=101))
        self.assertFalse(b.add(base|dict(angle_rad=math.nan),now_ns=101))

    def test_status_parser_and_literal_query_only(self):
        text='''Motor CAN1 : feedback OK
CAN1 diagnostics : bus-off=0
Motor drive : enabled, fault=0x00
Beam zero : set
Enabled : Yes
Angle : yaw:-0.037 rad, pitch:0 rad
QGimbal:/$ '''
        self.assertEqual(parse_status(text,123)['angle_rad'],-.037)
        p=PosixStatusPort.__new__(PosixStatusPort);p.fd=123
        with mock.patch('os.write') as write, mock.patch('os.read',return_value=text.encode()),mock.patch('select.select',return_value=([123],[],[])):
            self.assertTrue(p.read_status(threading.Event())['enabled'])
            write.assert_called_once_with(123,b'status\r')
        self.assertFalse(hasattr(p,'send_command'))

    def test_bad_crc_is_rejected_without_network(self):
        data=bytearray.fromhex(load(ROOT/'fixtures/observations.json')['samples'][0]['packet_hex']);data[-1]^=1
        class Stream:
            def recv_into(self,view):
                n=min(len(view),len(data));view[:n]=data[:n];del data[:n];return n
        with self.assertRaisesRegex(ValueError,'CRC'):recv_packet(Stream())

    def test_persistent_reference_flag_does_not_confirm(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'settings.json';c=defaults();c['reference_confirmed']=True
            path.write_text(json.dumps(c),encoding='utf-8')
            self.assertFalse(read_config(path)['reference_confirmed'])

    def test_jsonl_epoch_discards_pre_reset_history(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'angles.jsonl';now=time.monotonic_ns()
            base=dict(pc_receive_ns=now,angle_rad=-.037,enabled=True,feedback_ok=True,fault=0,source_epoch='a')
            path.write_text(json.dumps(base)+'\n',encoding='utf-8')
            source=JsonlSource(path)
            try:
                wait(lambda:source.snapshot()[0])
                previous=source.snapshot()[1]['epoch']
                with path.open('a',encoding='utf-8') as f:f.write(json.dumps(base|dict(pc_receive_ns=now+1,source_epoch='b'))+'\n')
                rows,health=wait(lambda:s if (s:=source.snapshot())[1]['epoch']>previous else None)
                self.assertEqual(len(rows),1);self.assertEqual(rows[0]['source_epoch'],'b')
            finally:source.close()


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        c=defaults();c['logging']['enabled']=False
        self.engine=JetsonService(c,run_dir=self.temp.name,demo=True)
        self.engine.start()
    def tearDown(self):
        self.engine.close();self.temp.cleanup()

    def live(self):
        return wait(lambda:s if (s:=self.engine.snapshot())['result']['demonstration_candidate_usable'] else None)

    def test_wire_clock_pairing_and_simulation_segregation(self):
        s=self.live();r=s['result']
        self.assertTrue(r['candidate_available']);self.assertIsNotNone(r['controller_age_interval_ms'])
        self.assertFalse(r['position_candidate_usable']);self.assertFalse(r['metric_valid'])
        self.assertTrue(r['simulated']);self.assertGreaterEqual(s['counts']['processed'],1)

    def test_velocity_reaches_api_without_upgrading_simulated_data(self):
        self.live()
        r=wait(lambda:r if (r:=self.engine.snapshot()['result'])['demonstration_velocity_usable'] else None)
        self.assertTrue(r['velocity_candidate_available']);self.assertFalse(r['velocity_candidate_usable'])
        self.assertEqual(r['velocity_timestamp_ns'],r['camera_read_ns'])
        self.assertEqual(r['velocity_clock_id'],r['device_clock'])
        self.assertGreaterEqual(r['velocity_sample_count'],2)
        self.engine.revoke_reference()
        self.assertFalse(self.engine.snapshot()['result']['demonstration_velocity_usable'])

    def test_prediction_is_separate_from_observed_velocity(self):
        self.live()
        r=wait(lambda:r if (r:=self.engine.snapshot()['result'])['demonstration_velocity_prediction_usable'] else None,5)
        self.assertFalse(r['velocity_candidate_available'])
        self.assertFalse(r['velocity_candidate_usable'])
        self.assertIsNone(r['velocity_candidate_mm_s'])
        self.assertIsNotNone(r['velocity_predicted_mm_s'])
        self.assertFalse(r['velocity_prediction_usable'])
        self.assertLessEqual(r['velocity_prediction_age_upper_ms'],100.)
        samples,health=self.engine.controller.snapshot()
        bad=[dict(x,enabled=False) for x in samples]
        with mock.patch.object(self.engine.controller,'snapshot',return_value=(bad,health)):
            self.assertFalse(self.engine.snapshot()['result']['demonstration_velocity_prediction_usable'])
        self.engine.revoke_reference()
        self.assertFalse(self.engine.snapshot()['result']['demonstration_velocity_prediction_usable'])

    def test_epoch_change_revokes_reference_immediately(self):
        self.live();self.engine.controller.invalidate('controller reset')
        self.assertFalse(self.engine.snapshot()['result']['reference_confirmed'])
        self.assertFalse(self.engine.snapshot()['result']['demonstration_candidate_usable'])

    def test_missing_frames_never_reuse_previous_position_as_current(self):
        self.live()
        out=wait(lambda:r if (r:=self.engine.snapshot()['result'])['state']=='LOST' else None,5)
        self.assertFalse(out['candidate_available']);self.assertFalse(out['demonstration_candidate_usable'])
        self.assertFalse(out['velocity_candidate_available']);self.assertIsNone(out['velocity_candidate_mm_s'])

    def test_reconnect_has_new_session(self):
        previous=self.live()['result']['session_id']
        for conn in list(self.engine.demo_device.clients):conn.shutdown(socket.SHUT_RDWR)
        now=wait(lambda:s if (s:=self.engine.snapshot())['result']['session_id'] not in (None,previous) else None)
        self.assertNotEqual(previous,now['result']['session_id'])

    def test_stop_marks_result_unusable_and_can_restart(self):
        self.live();self.engine.stop()
        r=self.engine.snapshot()['result'];self.assertFalse(r['connected'])
        self.assertFalse(r['demonstration_candidate_usable']);self.assertFalse(r['position_candidate_usable'])
        self.engine.start();self.live()

    def test_http_routes_and_no_arbitrary_command_api(self):
        self.live();server=make_server(self.engine,0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            url=f'http://127.0.0.1:{server.server_port}'
            with urlopen(url+'/api/latest') as r:
                payload=json.load(r)
                self.assertEqual(payload['schema'],'aim-jetson-result-v1')
                self.assertIn('velocity_candidate_mm_s',payload)
                self.assertIn('velocity_candidate_usable',payload)
            with urlopen(url) as r:page=r.read().decode()
            self.assertNotIn('__TOKEN__',page)
            import re
            token=re.search("const token='([^']+)'",page).group(1)
            request=Request(url+'/api/action',data=b'{"action":"enable"}',headers={'X-AIM-Token':token},method='POST')
            with self.assertRaises(HTTPError) as e:urlopen(request)
            self.assertEqual(e.exception.code,400)
            e.exception.close()
            request=Request(url+'/api/action',data=b'{"action":"stop"}',method='POST')
            with self.assertRaises(HTTPError) as e:urlopen(request)
            self.assertEqual(e.exception.code,403)
            e.exception.close()
        finally:server.shutdown();server.server_close();thread.join(2)

    def test_clock_and_controller_age_reject_invalid_pair(self):
        self.live()
        fixture=load(ROOT/'fixtures/observations.json')['samples'][0]
        j=self.engine.joiner;frame=fixture['frame'];samples=fixture['controller_samples'];bounds=fixture['offset_bounds']
        self.assertFalse(j.solve(frame,samples,None,reference_epoch_confirmed=True)['candidate_available'])
        self.assertFalse(j.solve(frame,samples,[0,51_000_000],reference_epoch_confirmed=True)['candidate_available'])
        self.assertFalse(j.solve(frame,samples,bounds,reference_epoch_confirmed=False)['candidate_available'])
        stale=[dict(x,pc_receive_ns=x['pc_receive_ns']-1_000_000_000) for x in samples]
        self.assertFalse(j.solve(frame,stale,bounds,reference_epoch_confirmed=True)['candidate_available'])

    def test_udp_local_output_contains_age_and_simulation_flag(self):
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as listener:
            listener.bind(('127.0.0.1',0));listener.settimeout(2)
            self.engine.config['output'].update(enabled=True,port=listener.getsockname()[1])
            self.live()
            value=json.loads(listener.recv(8192))
            self.assertTrue(value['simulated']);self.assertIn('estimated_age_ms',value)
            self.assertIn('velocity_candidate_mm_s',value)
            self.assertIn('velocity_candidate_usable',value)
            self.assertFalse(value['position_candidate_usable'])


if __name__=='__main__':unittest.main()
