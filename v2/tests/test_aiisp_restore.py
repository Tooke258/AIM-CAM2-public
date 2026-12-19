import json,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import run_aiisp_capture_ab as runner


class RestoreTests(unittest.TestCase):
    def backend(self):
        state={'value':'1','writes':[]}
        def write(section,key,value):state['value']=value;state['writes'].append(value);return 0
        def check(error):
            if error:raise RuntimeError(error)
        maix=SimpleNamespace(app=SimpleNamespace(get_sys_config_kv=lambda *args:state['value'],set_sys_config_kv=write),err=SimpleNamespace(check_raise=check))
        return state,maix
    def test_child_failure_restores_original_setting(self):
        state,maix=self.backend()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'run'
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(out)]),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=RuntimeError('child failed')):
                with self.assertRaisesRegex(RuntimeError,'child failed'):runner.main()
            self.assertEqual(state['value'],'1');self.assertTrue(json.loads((out/'restore.json').read_text())['verified'])
    def test_success_runs_abba_and_core_controls_then_restores(self):
        state,maix=self.backend()
        def child(command,**kwargs):
            path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(read_hz=60,config=dict(ai_isp_workmode=state['value']=='1'))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--output',str(Path(tmp)/'run')]),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
        self.assertEqual(state['writes'],['1','0','0','1','1','0','1'])
    def test_pipeline_keeps_sdk_input_and_restores_configuration(self):
        state,maix=self.backend();commands=[]
        def child(command,**kwargs):
            commands.append(command)
            path=Path(command[command.index('--output')+1]);path.mkdir()
            (path/'summary.json').write_text(json.dumps(dict(read_cadence=dict(hz=40),config=dict(ai_isp_workmode=state['value']=='1'))))
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(sys.modules,{'maix':maix}),patch.object(sys,'argv',['runner','--pipeline','--output',str(Path(tmp)/'run')]),patch.object(runner.signal,'signal'),patch.object(runner.subprocess,'run',side_effect=child):runner.main()
        self.assertEqual(len(commands),4)
        for command in commands:
            self.assertIn('--front-library',command);self.assertNotIn('--ivps-library',command)
            self.assertEqual(command[command.index('--exposure-us')+1],'8000')
        self.assertEqual(state['value'],'1')
