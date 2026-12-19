"""Run fresh-process official SDK AI ISP A/B, restoring the original setting."""
import argparse,json,os,signal,subprocess,sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=8.)
    p.add_argument('--pipeline',action='store_true',help='Use the complete official-SDK NV21 + exact native frontend pipeline')
    a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    from maix import app,err
    original=app.get_sys_config_kv('npu','ai_isp','__MISSING__')
    if original not in ('0','1'):raise RuntimeError('Expected an existing explicit AI ISP setting')
    (a.output/'original-config.json').write_text(json.dumps(dict(npu_ai_isp=original))+'\n')
    def interrupt(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupt)
    completed=[]
    try:
        # ABBA at the default affinity, then single-core controls.
        cases=[('on-a','1',None),('off-b','0',None),('off-c','0',None),('on-d','1',None)]
        if not a.pipeline:cases += [('on-cpu0','1',0),('off-cpu0','0',0)]
        for name,value,cpu in cases:
            err.check_raise(app.set_sys_config_kv('npu','ai_isp',value))
            if app.get_sys_config_kv('npu','ai_isp','')!=value:raise RuntimeError('Config write/readback mismatch')
            command=[sys.executable,str(Path(__file__).with_name('probe_aiisp_capture.py')),'--output',str(a.output/name),'--seconds',str(a.seconds)]
            if a.pipeline:
                command=[sys.executable,str(Path(__file__).with_name('live_glint_pipeline.py')),'--output',str(a.output/name),'--seconds',str(a.seconds),
                    '--library','/root/aim-glint-native-20261121/libaim_white_glint.so',
                    '--front-library','/root/aim-live-fast-20261121/libaim_nv21_front.so',
                    '--npu-model','/root/aim-real-10mm-intrough-20261118/yolo26-one2many.axmodel',
                    '--exposure-us','8000','--gain','1024','--preview-hz','5']
            if cpu is not None:command+=['--cpu',str(cpu)]
            print('STARTING',name,flush=True)
            with (a.output/f'{name}.log').open('w') as log:
                subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120)
            summary=json.loads((a.output/name/'summary.json').read_text())
            completed.append(dict(name=name,hz=summary['read_cadence']['hz'] if a.pipeline else summary['read_hz'],workmode=summary['config']['ai_isp_workmode']))
            print('FINISHED',json.dumps(completed[-1]),flush=True)
    finally:
        err.check_raise(app.set_sys_config_kv('npu','ai_isp',original))
        restored=app.get_sys_config_kv('npu','ai_isp','__MISSING__')
        (a.output/'restore.json').write_text(json.dumps(dict(original=original,restored=restored,verified=restored==original,completed=completed),indent=2)+'\n')
        if restored!=original:raise RuntimeError('Original AI ISP setting not restored')
        print('RESTORED_AI_ISP',restored,flush=True)


if __name__=='__main__':main()
