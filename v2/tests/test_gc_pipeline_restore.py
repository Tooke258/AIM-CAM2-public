import json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import run_gc_pipeline_ab as runner


class GcRunnerTests(unittest.TestCase):
    def backend(self):
        state={'value':'1','writes':[]}
        def write(section,key,value):state['value']=value;state['writes'].append(value);return 0
        def check(value):
            if value:raise RuntimeError(value)
        return state,SimpleNamespace(app=SimpleNamespace(get_sys_config_kv=lambda *args:state['value'],set_sys_config_kv=write),err=SimpleNamespace(check_raise=check))
    def test_failed_child_restores_ai_isp(self):
        state,maix=self.backend()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run'
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(out)]),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=RuntimeError('child failed')):
                with self.assertRaisesRegex(RuntimeError,'child failed'):runner.main()
            self.assertTrue(json.loads((out/'restore.json').read_text())['verified'])
        self.assertEqual(state['writes'],['0','1'])

    def test_launcher_abba_has_no_probes_or_priority_changes(self):
        state,maix=self.backend();commands=[];events=[]
        launcher=SimpleNamespace(start=lambda:events.append('stop'),finish=lambda:events.append('restore') or dict(restored=True))
        def child(command,**kwargs):
            commands.append(command);path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run'
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(out),'--launcher-controls','--long-seconds','90']),patch.object(runner.signal,'signal'),patch.object(runner,'LauncherServiceScope',return_value=launcher),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
            for name in ['launcher-off-b','launcher-off-c']:self.assertTrue(json.loads((out/(name+'-launcher.json')).read_text())['restored'])
        self.assertEqual([Path(c[c.index('--output')+1]).name for c in commands],['launcher-on-a','launcher-off-b','launcher-off-c','launcher-on-d'])
        self.assertEqual(events,['stop','restore','stop','restore'])
        for c in commands:
            for flag in ['--light-profile','--stage-profile','--consumer-nice']:self.assertNotIn(flag,c)
            self.assertIn('--defer-cycle-gc',c);self.assertEqual(c[c.index('--fps')+1],'30')
        self.assertEqual(state['value'],'1')

    def test_launcher_child_failure_restores_service_and_ai_isp(self):
        state,maix=self.backend();events=[]
        launcher=SimpleNamespace(start=lambda:events.append('stop'),finish=lambda:events.append('restore') or dict(restored=True))
        def child(command,**kwargs):
            path=Path(command[command.index('--output')+1])
            if path.name=='launcher-off-b':raise RuntimeError('child failed')
            path.mkdir();(path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run'
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(out),'--launcher-controls']),patch.object(runner.signal,'signal'),patch.object(runner,'LauncherServiceScope',return_value=launcher),patch.object(runner.subprocess,'run',side_effect=child):
                with self.assertRaisesRegex(RuntimeError,'child failed'):runner.main()
            self.assertTrue(json.loads((out/'launcher-off-b-launcher.json').read_text())['restored'])
        self.assertEqual(events,['stop','restore']);self.assertEqual(state['value'],'1')

    def test_scheduling_matrix_changes_one_factor_and_restores_desktop(self):
        state,maix=self.backend();commands=[]
        desktop=SimpleNamespace(start=lambda:None,finish=lambda:dict(restored=True))
        def child(command,**kwargs):
            commands.append(command);path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(Path(tmp)/'run'),'--scheduling-controls','--long-seconds','120']),patch.object(runner.signal,'signal'),patch.object(runner,'DesktopNiceScope',return_value=desktop) as ui,patch.object(runner.subprocess,'run',side_effect=child):runner.main()
            self.assertTrue(json.loads((Path(tmp)/'run/desktop-d-desktop.json').read_text())['restored'])
        self.assertEqual(['--light-profile' in c for c in commands],[False,True,True,True])
        self.assertEqual(['--consumer-nice' in c for c in commands],[False,False,True,False])
        ui.assert_called_once_with(10);self.assertEqual(state['value'],'1')

    def test_stage_controls_only_enable_diagnostics_in_two_runs(self):
        state,maix=self.backend();commands=[]
        def child(command,**kwargs):
            commands.append(command)
            path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(Path(tmp)/'run'),'--stage-controls','--long-seconds','120']),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
        self.assertEqual(['--stage-profile' in c for c in commands],[False,True,True])
        for command in commands:
            self.assertIn('--defer-cycle-gc',command);self.assertEqual(command[command.index('--fps')+1],'30')
        self.assertEqual(state['writes'],['0','1'])

    def test_cycle_gc_abba_keeps_30fps_and_other_controls_fixed(self):
        state,maix=self.backend();commands=[]
        def child(command,**kwargs):
            commands.append(command)
            path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(Path(tmp)/'run'),'--cycle-gc-controls','--long-seconds','120']),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
        self.assertEqual(['--defer-cycle-gc' in c for c in commands],[False,True,True,False])
        for command in commands:
            self.assertEqual(command[command.index('--fps')+1],'30')
            self.assertEqual(command[command.index('--seconds')+1],'120.0')
            for flag in ['--precollect','--compact-trace','--defer-preview','--no-roi-crc']:self.assertIn(flag,command)
        self.assertEqual(state['writes'],['0','1'])

    def test_30fps_matrix_uses_real_camera_setting_and_restores(self):
        state,maix=self.backend();commands=[];settings=[]
        def child(command,**kwargs):
            commands.append(command);settings.append(state['value'])
            path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(Path(tmp)/'run'),'--fps30-controls','--long-seconds','120','--seconds','60']),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
            self.assertTrue(json.loads((Path(tmp)/'run/restore.json').read_text())['verified'])
        self.assertEqual(len(commands),4)
        self.assertEqual(settings,['0','0','0','1'])
        for command in commands:self.assertEqual(command[command.index('--fps')+1],'30')
        for command in commands[1:]:
            for flag in ['--precollect','--compact-trace','--no-roi-crc','--defer-preview']:self.assertIn(flag,command)
        self.assertEqual(state['value'],'1')
    def test_controls_only_change_precollection_and_trace(self):
        state,maix=self.backend();commands=[]
        def child(command,**kwargs):
            commands.append(command)
            path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(Path(tmp)/'run'),'--long-seconds','0']),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
        self.assertEqual(len(commands),4)
        self.assertNotIn('--precollect',commands[0]);self.assertIn('--precollect',commands[1])
        self.assertIn('--compact-trace',commands[2]);self.assertNotIn('--compact-trace',commands[3])
        for command in commands:
            self.assertNotIn('--ivps-library',command)
            self.assertEqual(command[command.index('--exposure-us')+1],'8000')
        self.assertEqual(state['value'],'1')

    def test_deferred_abba_only_changes_rendering_schedule(self):
        state,maix=self.backend();commands=[]
        def child(command,**kwargs):
            commands.append(command)
            path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(Path(tmp)/'run'),'--deferred-controls','--long-seconds','0']),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
        self.assertEqual(['--defer-preview' in c for c in commands],[False,True,True,False])
        for command in commands:
            for flag in ['--precollect','--compact-trace','--no-roi-crc','--preview-after-release']:
                self.assertIn(flag,command)
        self.assertEqual(state['value'],'1')

    def test_io_controls_keep_gc_and_sdk_conditions_fixed(self):
        state,maix=self.backend();commands=[]
        def child(command,**kwargs):
            commands.append(command)
            path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(frames=10,read_cadence=dict(hz=30),source_age_ms=dict(p95=50))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(Path(tmp)/'run'),'--io-controls']),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
        actual=[('--preview-after-release' in c,'--no-roi-crc' in c) for c in commands]
        self.assertEqual(actual,[(False,False),(True,False),(False,True),(True,True),(False,False),(True,True)])
        for command in commands:
            self.assertIn('--precollect',command);self.assertIn('--compact-trace',command)
            self.assertNotIn('--ivps-library',command)
        self.assertEqual(state['value'],'1')
