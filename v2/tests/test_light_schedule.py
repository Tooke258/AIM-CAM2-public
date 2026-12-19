import sys,unittest,tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from light_schedule import LightThreadProbe,LightStageProbe,NiceScope,DesktopNiceScope,thread_inventory


class SchedulingTests(unittest.TestCase):
    def test_thread_inventory_records_identity_policy_and_vanished_thread_without_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for tid in [44,45,46]:
                p=root/'44/task'/str(tid);p.mkdir(parents=True)
                (p/'stat').write_text(f'{tid} (name (with) parens) '+' '.join(['S']+['0']*18+['42']))
                (p/'schedstat').write_text('500 100 3')
                if tid!=46:(p/'comm').write_text('worker\n')
            backend=SimpleNamespace(PRIO_PROCESS=0,getpid=lambda:44,getpriority=lambda k,t:0 if t==44 else 5,sched_getscheduler=lambda t:0,sched_getparam=lambda t:SimpleNamespace(sched_priority=0),sched_getaffinity=lambda t:{0} if t==44 else {1,0})
            info=thread_inventory(root,backend=backend)
        self.assertEqual(info['pid'],44);self.assertEqual(info['vanished'],[46])
        self.assertEqual([r['tid'] for r in info['threads']],[44,45])
        self.assertEqual(info['threads'][1]['affinity'],[0,1]);self.assertEqual(info['threads'][1]['nice'],5)
        self.assertEqual(info['threads'][0]['start_ticks'],42)
        self.assertEqual(info['threads'][0]['schedstat'],[500,100,3])

    def test_failed_priority_request_can_be_finished_without_an_invented_change(self):
        backend=SimpleNamespace(PRIO_PROCESS=0,getpriority=lambda *a:0,setpriority=lambda *a:(_ for _ in ()).throw(PermissionError('denied')),sched_getscheduler=lambda _:0)
        scope=NiceScope(-10,backend)
        with self.assertRaises(PermissionError):scope.start()
        self.assertTrue(scope.finish()['restored']);self.assertEqual(scope.info['after'],0)
    def test_stage_probe_separates_cpu_from_wall_without_more_proc_reads(self):
        with patch('light_schedule.os.open',return_value=9),patch('light_schedule.os.pread',side_effect=[b'100 200 3',b'600 900 5'],create=True) as read,patch('light_schedule.os.close'),patch('light_schedule.time.thread_time_ns',side_effect=[1000000,3000000,4000000,4000000]):
            p=LightStageProbe();p.begin(10000000);p.mark('roi_copy',20000000);r=p.finish(30000000);p.close()
        self.assertEqual(read.call_count,2)
        self.assertEqual(r['stages']['roi_copy'],dict(wall_ms=10.,thread_cpu_ms=2.,wall_minus_thread_cpu_ms=8.))
        self.assertEqual(r['stages']['head_copy']['thread_cpu_ms'],1.)
        self.assertEqual(r['thread_cpu_ms'],3.)
        self.assertEqual(r['sched_runqueue_ns'],700)
        self.assertEqual(p.points,[])

    def test_stage_probe_keeps_signed_clock_differences_and_no_frame_history(self):
        with patch('light_schedule.os.open',return_value=9),patch('light_schedule.os.pread',return_value=b'0 0 0',create=True),patch('light_schedule.os.close'),patch('light_schedule.time.thread_time_ns',side_effect=iter(range(0,4000000000,1000000))):
            p=LightStageProbe();first=None
            for i in range(500):
                p.begin(i*10000000);p.mark('rgb_input',i*10000000+500000);r=p.finish(i*10000000+2000000)
                if first is None:first=r
                self.assertEqual(p.points,[])
            p.close()
        self.assertEqual(first['stages']['rgb_input']['wall_minus_thread_cpu_ms'],-.5)
        self.assertIsNot(first['stages'],r['stages'])
    def fake_proc(self,root):
        for tid in [111,112]:
            p=root/str(tid);p.mkdir()
            (p/'stat').write_text(f'{tid} (desktop) '+' '.join(['S']+['0']*18+['42']))
        (root/'111/cmdline').write_bytes(b'/maixapp/apps/launcher/launcher\0daemon\0')
        for tid in [111,112]:(root/'111/task'/str(tid)).mkdir(parents=True)
    def test_desktop_partial_change_failure_restores_all_threads(self):
        state={111:0,112:0}
        def change(kind,tid,value):
            if tid==112 and value==10:raise PermissionError('injected failure')
            state[tid]=value
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fake_proc(root)
            with patch('light_schedule.os.getpriority',side_effect=lambda k,t:state[t],create=True),patch('light_schedule.os.setpriority',side_effect=change,create=True),patch('light_schedule.os.PRIO_PROCESS',0,create=True):
                p=DesktopNiceScope(10,root)
                with self.assertRaises(PermissionError):p.start()
                self.assertTrue(p.info['restored']);self.assertEqual(state,{111:0,112:0})
    def test_desktop_restores_late_threads_to_uniform_original_value(self):
        state={111:0,112:0}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.fake_proc(root)
            with patch('light_schedule.os.getpriority',side_effect=lambda k,t:state[t],create=True),patch('light_schedule.os.setpriority',side_effect=lambda k,t,v:state.__setitem__(t,v),create=True),patch('light_schedule.os.PRIO_PROCESS',0,create=True):
                p=DesktopNiceScope(10,root);p.start()
                (root/'111/task/113').mkdir();(root/'113').mkdir()
                (root/'113/stat').write_text('113 (desktop) '+' '.join(['S']+['0']*18+['44']));state[113]=10
                p.finish();self.assertTrue(p.info['restored']);self.assertEqual(set(state.values()),{0})
    def test_cached_probe_uses_fixed_fd_and_preserves_raw_deltas(self):
        with patch('light_schedule.os.open',return_value=9) as op,patch('light_schedule.os.pread',side_effect=[b'100 200 3',b'600 900 5'],create=True) as read,patch('light_schedule.os.close') as close,patch('light_schedule.time.thread_time_ns',side_effect=[1000,3001000]):
            p=LightThreadProbe();p.begin(10000000);r=p.finish(20000000);p.close();p.close()
        self.assertEqual(r['wall_ms'],10);self.assertEqual(r['thread_cpu_ms'],3)
        self.assertEqual(r['sched_runqueue_ns'],700);self.assertEqual(r['sched_slices'],2)
        op.assert_called_once();close.assert_called_once_with(9)
        self.assertEqual([c.args for c in read.call_args_list],[(9,128,0),(9,128,0)])
    def test_nice_is_restored_after_exception_without_policy_change(self):
        state={'nice':0};writes=[]
        def set_value(kind,tid,value):state['nice']=value;writes.append(value)
        backend=SimpleNamespace(PRIO_PROCESS=0,getpriority=lambda *args:state['nice'],setpriority=set_value,sched_getscheduler=lambda _:0)
        p=NiceScope(-10,backend)
        try:
            p.start();self.assertEqual(state['nice'],-10);raise ValueError('capture failure')
        except ValueError:pass
        finally:p.finish()
        self.assertEqual(state['nice'],0);self.assertEqual(writes,[-10,0]);self.assertTrue(p.info['restored'])
        p.finish();self.assertEqual(writes,[-10,0])
