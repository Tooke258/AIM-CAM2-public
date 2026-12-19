from pathlib import Path
import sys,types,unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from capture_rr_scope import CaptureRrScope


class Backend:
    SCHED_OTHER=0;SCHED_RR=2
    def __init__(self):self.policy=0;self.priority=0;self.affinity={1};self.calls=[];self.deny=False
    def getpid(self):return 123
    def sched_getscheduler(self,pid):return self.policy
    def sched_getparam(self,pid):return types.SimpleNamespace(sched_priority=self.priority)
    def sched_getaffinity(self,pid):return self.affinity
    def sched_get_priority_min(self,policy):return 1
    def sched_param(self,priority):return types.SimpleNamespace(sched_priority=priority)
    def sched_setscheduler(self,pid,policy,param):
        self.calls.append((pid,policy,param.sched_priority))
        if self.deny and policy==2:raise PermissionError('RR not allowed')
        self.policy,self.priority=policy,param.sched_priority


class RrScopeTests(unittest.TestCase):
    def test_only_current_owner_is_changed_and_original_policy_restored(self):
        backend=Backend();records=[]
        scope=CaptureRrScope(backend=backend,inventory=lambda:{},record=lambda v:records.append(v['restored']))
        scope.start();self.assertEqual((backend.policy,backend.priority),(2,1))
        scope.finish();scope.finish()
        self.assertEqual(backend.calls,[(0,2,1),(0,0,0)])
        self.assertEqual(records,[False,False,True])

    def test_wrong_core_or_preexisting_rt_policy_is_not_changed(self):
        for affinity,policy in [({0},0),({0,1},0),({1},2)]:
            b=Backend();b.affinity=affinity;b.policy=policy
            with self.assertRaises(RuntimeError):CaptureRrScope(backend=b,inventory=lambda:{}).start()
            self.assertEqual(b.calls,[])

    def test_denied_rr_attempt_restores_and_propagates_no_silent_fallback(self):
        b=Backend();b.deny=True;scope=CaptureRrScope(backend=b,inventory=lambda:{})
        with self.assertRaises(PermissionError):scope.start()
        self.assertTrue(scope.info['restored']);self.assertEqual(b.policy,0)


if __name__=='__main__':unittest.main()
