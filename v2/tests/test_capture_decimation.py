from pathlib import Path
import sys,json,tempfile,unittest,types
from unittest.mock import patch
import numpy as np
V2=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(V2/'maixcam2_capture_app'),str(V2/'tools'),str(V2/'maixcam2_viewfinder_app')]
import capture_core as core
from material_dataset import MaterialDataset
from replay_dataset import ReplayDataset
from capture_camera import CaptureCamera


class Clock:
    now=100_000_000
    def __call__(self):return self.now


class Source:
    def __init__(self,clock,holder,stop_after=None,fail_after=None,repeat_timestamp_at=None):
        self.clock,self.holder=clock,holder;self.stop_after=stop_after;self.fail_after=fail_after
        self.repeat_timestamp_at=repeat_timestamp_at
        self.raw=np.zeros((1620,1920),np.uint8);self.packets=[];self.controls={};self.closed=False
    def drain(self,n):pass
    def read(self):
        i=len(self.packets)
        if i==self.fail_after:raise RuntimeError('injected read failure')
        a=self.clock.now;self.clock.now+=16_666_667
        b=self.clock.now
        if i==self.repeat_timestamp_at:a=b=self.packets[-1].read_return_ns
        self.raw.fill((i+1)%256);p=core.FramePacket(self.raw,self.raw,a,b);self.packets.append(p)
        if self.stop_after is not None and len(self.packets)>=self.stop_after:self.holder['job'].stop()
        return p
    def close(self):self.closed=True;self.raw.fill(99)


class DecimationTests(unittest.TestCase):
    def run_job(self,tmp,**kwargs):
        available=kwargs.pop('available',1024*core.MIB)
        clock=Clock();holder={};source=Source(clock,holder,**kwargs)
        job=core.CaptureJob(tmp,dict(roi=[0,0,64,64],fps=30,source_fps=60,seconds=120),lambda _:source,
             memory_probe=lambda:available,clock=clock,countdown_seconds=0)
        holder['job']=job;job.start();job.thread.join(10);self.assertFalse(job.thread.is_alive())
        self.assertEqual(job.snapshot()['state'],'DONE')
        return job,source,MaterialDataset(job.directory,True)

    def test_old_settings_keep_mode_and_cycle_reaches_60_to_30(self):
        old=core.validate_settings(dict(fps=30))
        self.assertEqual(core.source_rate(old),30)
        mode=core.next_capture_mode(old)
        self.assertEqual((core.source_rate(mode),mode['fps']),(60,30))
        mode=core.next_capture_mode(mode);self.assertEqual((core.source_rate(mode),mode['fps']),(60,60))
        mode=core.next_capture_mode(mode);self.assertEqual((core.source_rate(mode),mode['fps']),(30,30))
        for bad in [dict(fps=60,source_fps=30),dict(source_fps=True),dict(source_fps=120),dict(source_fps=60,exposure_us=20000)]:
            with self.assertRaises(ValueError):core.validate_settings(bad)

    def test_decimation_preserves_true_timestamps_and_releases_skipped_owners(self):
        with tempfile.TemporaryDirectory() as tmp:
            job,source,d=self.run_job(tmp,stop_after=8)
            self.assertEqual([r['sdk_read_index'] for r in d.rows],[0,2,4,6])
            self.assertEqual([r['read_return_ns'] for r in d.rows],[source.packets[i].read_return_ns for i in [0,2,4,6]])
            for row,pixels in d.frames():self.assertTrue(np.all(pixels==row['sdk_read_index']+1))
            self.assertTrue(all(p.raw is None and p.owner is None for p in source.packets))
            self.assertTrue(source.closed);self.assertIsNone(job.source_timings)
            self.assertEqual(d.meta['selection']['successful_sdk_reads'],8)
            self.assertEqual(d.meta['selection']['intentional_skips'],4)
            self.assertEqual([e['saved_frame_id'] for e in d.read_events],[0,None,1,None,2,None,3,None])
            self.assertFalse(d.meta['source_frame_id_valid'])
            self.assertAlmostEqual(d.meta['timing']['read_hz'],30,places=4)
            self.assertAlmostEqual(d.meta['selection']['source_timing']['read_hz'],60,places=4)

    def test_capacity_stops_after_last_selected_frame_without_extra_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            job,source,d=self.run_job(tmp,available=256*core.MIB+200_000)
            capacity=d.meta['plan']['capacity'];self.assertEqual(d.count,capacity)
            self.assertEqual(len(source.packets),2*capacity-1)
            self.assertEqual(d.meta['selection']['intentional_skips'],capacity-1)
            self.assertEqual(d.meta['stop_reason'],'ram_capacity')
            self.assertLessEqual(d.meta['plan']['allocated_bytes'],200_000)

    def test_skipped_read_timestamps_are_validated(self):
        with tempfile.TemporaryDirectory() as tmp:
            job,source,d=self.run_job(tmp,repeat_timestamp_at=1)
            self.assertEqual(d.count,1)
            self.assertEqual(d.meta['stop_reason'],'capture_error')
            self.assertIn('Non-increasing',d.meta['capture_error'])
            self.assertTrue(all(p.owner is None for p in source.packets))

    def test_partial_read_failure_and_failed_save_keep_auditable_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            job,source,d=self.run_job(tmp,fail_after=5)
            self.assertEqual(d.count,3)
            self.assertEqual(d.meta['selection']['successful_sdk_reads'],5)
            self.assertEqual(d.meta['selection']['intentional_skips'],2)
            self.assertIn('injected',d.meta['capture_error'])
        with tempfile.TemporaryDirectory() as tmp:
            clock=Clock();holder={};source=Source(clock,holder,stop_after=8)
            job=core.CaptureJob(tmp,dict(roi=[0,0,64,64],source_fps=60),lambda _:source,
                memory_probe=lambda:1024*core.MIB,clock=clock,countdown_seconds=0);holder['job']=job
            with patch.object(core,'save_session',side_effect=OSError('disk full')):
                job.start();job.thread.join(10)
            self.assertEqual(job.snapshot()['state'],'SAVE_FAILED')
            self.assertIsNotNone(job.source_timings);self.assertIsNotNone(job.sdk_read_indices)
            self.assertTrue(job.retry_save());job.thread.join(10)
            d=MaterialDataset(job.directory,True);self.assertEqual(d.count,4)
            self.assertIsNone(job.source_timings)

    def test_audit_corruption_detected_and_replay_tracks_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            job,_,d=self.run_job(tmp,stop_after=4)
            with ReplayDataset(job.directory) as replay:
                self.assertIn('sdk_reads.jsonl',replay.file_hashes)
                p=job.directory/'sdk_reads.jsonl';rows=[json.loads(x) for x in p.read_text().splitlines()]
                rows[1]['decision']='saved'
                p.write_text(''.join(json.dumps(x)+'\n' for x in rows))
                with self.assertRaisesRegex(ValueError,'changed'):replay.verify_unchanged()
            with self.assertRaisesRegex(ValueError,'decision'):MaterialDataset(job.directory)

    def test_copy_failure_is_not_classified_as_an_intentional_skip(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(core,'copy_nv21',side_effect=ValueError('bad pixels')):
            _,_,d=self.run_job(tmp,stop_after=1)
            self.assertEqual(d.count,0)
            self.assertEqual(d.meta['selection']['intentional_skips'],0)
            self.assertEqual(d.meta['selection']['unsaved_selected_reads'],1)
            self.assertEqual(d.read_events[0]['decision'],'selected_copy_failed')

    def test_sidecar_publish_failure_can_retry_without_losing_source_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            original=Path.replace
            def fail_sdk(source,target):
                if source.name=='sdk_reads.jsonl.part':raise OSError('injected audit publish failure')
                return original(source,target)
            clock=Clock();holder={};source=Source(clock,holder,stop_after=4)
            job=core.CaptureJob(tmp,dict(roi=[0,0,64,64],source_fps=60),lambda _:source,
                memory_probe=lambda:1024*core.MIB,clock=clock,countdown_seconds=0);holder['job']=job
            with patch.object(Path,'replace',fail_sdk):job.start();job.thread.join(10)
            self.assertEqual(job.snapshot()['state'],'SAVE_FAILED')
            self.assertTrue(job.retry_save());job.thread.join(10)
            d=MaterialDataset(job.directory,True)
            self.assertEqual(d.count,2);self.assertEqual(len(d.read_events),4)

    def test_adapter_uses_camera_rate_for_constructor_and_preview_coordinates(self):
        calls=[]
        class Camera:
            def __init__(self,*args,**kwargs):calls.append(('constructor',kwargs['fps']))
            def exp_mode(self,value=None):return 'manual'
            def skip_frames(self,n):pass
            def close(self):pass
        fake=types.SimpleNamespace(camera=types.SimpleNamespace(Camera=Camera,AeMode=types.SimpleNamespace(Manual=1),
                 get_device_name=lambda:'sc850sl'),image=types.SimpleNamespace(Format=types.SimpleNamespace(FMT_YVU420SP=0)))
        with patch.dict(sys.modules,{'maix':fake}),patch('camera_controls.configure_capture',side_effect=lambda cam,fps,*_:calls.append(('controls',fps)) or {}):
            adapter=CaptureCamera(core.validate_settings(dict(fps=30,source_fps=60)))
        self.assertEqual(calls,[('constructor',60),('controls',60)])
        self.assertEqual(adapter.preview_geometry['ivps_extent'],[1920,1080])
        self.assertEqual(adapter.controls['requested_fps'],30)
        self.assertEqual(adapter.controls['camera_fps_requested'],60)


if __name__=='__main__':unittest.main()
