import sys,unittest
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from launcher_service import LauncherServiceScope


class LauncherServiceTests(unittest.TestCase):
    def backend(self, fail_stop=False):
        state={'active':'active','commands':[]}
        def run(args,**kwargs):
            self.assertEqual(args[0],'systemctl');self.assertEqual(args[-1],'launcher.service')
            self.assertEqual(kwargs['timeout'],20);self.assertTrue(kwargs['check'])
            state['commands'].append(args[1])
            if args[1]=='stop':
                state['active']='inactive'
                if fail_stop:raise TimeoutError('injected after stop')
            if args[1]=='start':state['active']='active'
            return SimpleNamespace(stdout=f"ActiveState={state['active']}\nKillMode=control-group\n")
        return state,run

    def test_stop_and_restore_without_disabling_boot(self):
        state,run=self.backend();scope=LauncherServiceScope(run)
        scope.start();self.assertEqual(state['active'],'inactive')
        scope.finish();scope.finish();self.assertEqual(state['active'],'active')
        self.assertEqual(state['commands'],['show','stop','show','start','show'])
        self.assertTrue(scope.info['restored'])

    def test_partial_stop_failure_recovers_service(self):
        state,run=self.backend(True);scope=LauncherServiceScope(run)
        with self.assertRaises(TimeoutError):scope.start()
        self.assertEqual(state['active'],'active');self.assertTrue(scope.info['restored'])

    def test_inactive_initial_service_is_left_alone(self):
        state,run=self.backend();state['active']='inactive';scope=LauncherServiceScope(run)
        with self.assertRaisesRegex(RuntimeError,'Expected active'):scope.start()
        self.assertIsNone(scope.finish());self.assertEqual(state['commands'],['show'])
