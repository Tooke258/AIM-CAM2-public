from contextlib import nullcontext
import importlib.util
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

path=Path(__file__).resolve().parents[1]/'maixcam2_glint_app/main.py'
spec=importlib.util.spec_from_file_location('glint_app_test',path)
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)


class GlintAppTests(unittest.TestCase):
    def test_exposure_override_is_saved_validated_and_forwarded(self):
        import glint_settings
        self.assertIsNone(glint_settings.validate({})['exposure_us'])
        self.assertIsNone(entry.arguments(['--headless']).exposure_us)
        state={'value':'1'}
        def write(_section,_key,value):state['value']=value;return 0
        app=SimpleNamespace(get_sys_config_kv=lambda *a:state['value'],set_sys_config_kv=write,set_exit_flag=lambda v:None)
        err=SimpleNamespace(check_raise=lambda x:None)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for value in (2500,2750,3000):
                settings=glint_settings.validate(dict(exposure_us=value))
                glint_settings.save(root/'settings.json',settings)
                self.assertEqual(glint_settings.load(root/'settings.json')[0]['exposure_us'],value)
                seen=[]
                with patch.object(entry,'runtime_outputs',return_value={}),patch.object(entry,'PIPELINE_MODULE','parallel_glint_app_baseline'):
                    entry.run_capture(root,root,3,(app,err),lambda:seen.extend(sys.argv),exposure_us=value)
                self.assertEqual(seen[seen.index('--exposure-us')+1],str(value))
                self.assertEqual(seen[seen.index('--exposure-override-us')+1],str(value))
            for value in (True,2500.,2000,'2500'):
                with self.subTest(value=value),self.assertRaises(ValueError):glint_settings.validate(dict(exposure_us=value))
        self.assertEqual(state['value'],'1')

    def test_parallel_home_and_confirmation_use_selected_exposure(self):
        import glint_panel_view as view,glint_settings
        with patch.object(view,'CPU_PRIORITY_LABEL','CPU0/1 -10'),patch.object(view,'EXPOSURE_BASELINE_LABEL','3000 us (base)'):
            for value,label in ((None,'3000 us (base)'),(2500,'2500 us'),(2750,'2750 us'),(3000,'3000 us')):
                settings=glint_settings.validate(dict(exposure_us=value))
                controls=view.controls('home',settings)
                self.assertEqual(next(x[1] for x in controls if x[0]=='exposure'),'Exposure: '+label)
                self.assertEqual(view.exposure_label(settings),label)
                canvas,_=view.render(640,480,'confirm',settings)
                self.assertEqual(canvas.shape[:2],(480,640))

    def test_ui_isp_is_fixed_before_panel_and_restored_after_panel_exit(self):
        for original in ('0','1'):
            for fail in (False,True):
                state={'value':original};events=[]
                def write(_section,_key,value):state['value']=value;return 0
                app=SimpleNamespace(get_sys_config_kv=lambda *a:state['value'],set_sys_config_kv=write,set_app_id=lambda v:None)
                err=SimpleNamespace(check_raise=lambda value:None)
                def panel(_root,_capture):
                    events.append(('display_open',state['value']))
                    try:
                        with tempfile.TemporaryDirectory() as tmp,patch.object(entry,'runtime_outputs',return_value={}):
                            for _ in range(2):
                                root=Path(tmp)
                                entry.run_capture(root,root,3,(app,err),lambda:events.append(('camera',state['value'])))
                                self.assertEqual(state['value'],'0')
                        if fail:raise RuntimeError('panel failure')
                    finally:events.append(('display_closed',state['value']))
                with self.subTest(original=original,fail=fail),patch.dict(sys.modules,maix=SimpleNamespace(app=app,err=err),glint_panel=SimpleNamespace(run=panel)),patch.object(entry,'verify_assets',return_value={}),patch.object(entry,'desktop_pids',return_value=[]):
                    if fail:
                        with self.assertRaisesRegex(RuntimeError,'panel failure'):entry.main(['--ui'])
                    else:entry.main(['--ui'])
                self.assertEqual(events,[('display_open','0'),('camera','0'),('camera','0'),('display_closed','0')])
                self.assertEqual(state['value'],original)

    def test_ui_isp_unknown_configuration_does_not_open_panel(self):
        app=SimpleNamespace(get_sys_config_kv=lambda *a:'__MISSING__')
        with self.assertRaisesRegex(RuntimeError,'explicit AI ISP'):
            with entry.ui_capture_isp((app,None)):
                self.fail('Panel must not start with unknown ISP configuration')

    def test_producer_priority_is_opt_in_and_zero_is_forwarded(self):
        self.assertIsNone(entry.arguments(['--continuous']).producer_nice)
        self.assertEqual(entry.arguments(['--producer-nice','-10']).producer_nice,-10)
        state={'value':'1'}
        def write(_section,_key,v):state['value']=v;return 0
        app=SimpleNamespace(get_sys_config_kv=lambda *a:state['value'],set_sys_config_kv=write,set_exit_flag=lambda v:None)
        err=SimpleNamespace(check_raise=lambda x:None)
        with tempfile.TemporaryDirectory() as tmp,patch.object(entry,'runtime_outputs',return_value={}):
            for value in [0,-10]:
                seen=[];p=Path(tmp)
                entry.run_capture(p,p,30,(app,err),lambda:seen.extend(sys.argv),continuous=True,producer_nice=value)
                self.assertEqual(seen[seen.index('--producer-nice')+1],str(value))
        self.assertEqual(state['value'],'1')
    def test_continuous_light_probe_is_explicit_and_forwarded(self):
        self.assertFalse(entry.arguments(['--continuous']).light_profile)
        self.assertTrue(entry.arguments(['--continuous','--light-profile']).light_profile)
        state={'value':'1'};seen=[]
        def write(_section,_key,v):state['value']=v;return 0
        app=SimpleNamespace(get_sys_config_kv=lambda *a:state['value'],set_sys_config_kv=write,set_exit_flag=lambda v:None)
        err=SimpleNamespace(check_raise=lambda x:None)
        with tempfile.TemporaryDirectory() as tmp,patch.object(entry,'runtime_outputs',return_value={}):
            p=Path(tmp)
            entry.run_capture(p,p,30,(app,err),lambda:seen.extend(sys.argv),continuous=True,light_profile=True)
        self.assertIn('--light-profile',seen);self.assertIn('--stream-output',seen)
        self.assertEqual(state['value'],'1')
    def test_unexported_desktop_pwm_does_not_require_a_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'duty_cycle'
            # write_text would create an ordinary missing file, unlike sysfs:
            # model the missing parent that the desktop destructor removes.
            p=Path(tmp)/'pwm3/duty_cycle'
            with patch.object(entry,'Path',return_value=p):
                self.assertIsNone(entry.runtime_outputs()['backlight_duty_cycle'])
                p.parent.mkdir();p.write_text('47500')
                self.assertEqual(entry.runtime_outputs()['backlight_duty_cycle'],'0')

    def test_launcher_empty_and_packed_start_parameters(self):
        self.assertEqual(entry.arguments([''],'--seconds 30').seconds,30)
        self.assertEqual(entry.arguments(['--seconds 45']).seconds,45)
        self.assertEqual(entry.arguments(['--seconds','60'],'--seconds 30').seconds,60)
        self.assertEqual(entry.arguments(['']).seconds,120)
        self.assertEqual(entry.arguments(['--continuous']).seconds,0)
        self.assertEqual(entry.arguments(['--continuous','--seconds','600']).seconds,600)
        for value in ['0','121','inf','nan']:
            with self.assertRaises(SystemExit):entry.arguments(['--seconds',value])

    def test_worker_failure_restores_ai_isp_argv_and_signal_handlers(self):
        state={'value':'1','exit':False};seen=[]
        def write(_section,_key,v):state['value']=v;return 0
        app=SimpleNamespace(get_sys_config_kv=lambda *a:state['value'],set_sys_config_kv=write,set_exit_flag=lambda v:state.__setitem__('exit',v))
        err=SimpleNamespace(check_raise=lambda x:None)
        original_argv=sys.argv
        original_handler=signal.getsignal(signal.SIGTERM)
        def pipeline():
            seen.extend(sys.argv)
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
            raise RuntimeError('capture failed')
        with tempfile.TemporaryDirectory() as tmp,patch.object(entry,'runtime_outputs',return_value=dict(light_readback=1,backlight_duty_cycle='0')):
            root=Path(tmp)
            with self.assertRaisesRegex(RuntimeError,'capture failed'):entry.run_capture(root,root,30,(app,err),pipeline)
            import json
            restore=json.loads((root/'restore.json').read_text())
            self.assertTrue(restore['verified']);self.assertEqual(restore['requested_stop_signals'],[signal.SIGTERM])
        self.assertIs(sys.argv,original_argv);self.assertEqual(signal.getsignal(signal.SIGTERM),original_handler)
        self.assertEqual(state['value'],'1');self.assertTrue(state['exit'])
        self.assertIn('--app-exit',seen);self.assertNotIn('--light-profile',seen)
        self.assertEqual(seen[seen.index('--fps')+1],'30')

    def test_dependency_bundle_includes_dynamic_model_and_frontend_imports(self):
        from prepare_glint_app import dependency_files
        tools=Path(__file__).resolve().parents[1]/'tools'
        files={x.name for x in dependency_files(tools)}
        self.assertTrue({'live_glint_pipeline.py','maixcam2_yolo_raw.py','nv21_front_native.py','white_glint_native.py','camera_controls.py','slot_preview.py'}<=files)
