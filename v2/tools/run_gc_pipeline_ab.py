"""Fresh-process GC/trace controls at one AI ISP setting, then restore it."""
import argparse,json,signal,subprocess,sys
from pathlib import Path
from light_schedule import DesktopNiceScope
from launcher_service import LauncherServiceScope


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=12.)
    p.add_argument('--long-seconds',type=float,default=60.)
    p.add_argument('--io-controls',action='store_true',help='Compare preview slot ownership and diagnostic CRC; keep GC optimizations fixed')
    p.add_argument('--deferred-controls',action='store_true',help='ABBA comparison of in-loop versus post-capture preview rendering; CRC off and GC controls fixed')
    p.add_argument('--fps30-controls',action='store_true',help='30 Hz capture check, two OFF long runs, and one ON control; deferred preview and CRC off')
    p.add_argument('--cycle-gc-controls',action='store_true',help='ABBA at 30 Hz: default cycle GC / deferred / deferred / default; each --long-seconds')
    p.add_argument('--stage-controls',action='store_true',help='30 Hz GC-deferred control followed by two CPU/wall diagnostic runs')
    p.add_argument('--scheduling-controls',action='store_true',help='Plain / light probes / consumer nice -10 / desktop nice +10; each --long-seconds')
    p.add_argument('--launcher-controls',action='store_true',help='Unprofiled 30 Hz launcher service ON/OFF/OFF/ON, restoring after each OFF run')
    a=p.parse_args();a.output.mkdir(exist_ok=False,parents=True)
    from maix import app,err
    original=app.get_sys_config_kv('npu','ai_isp','__MISSING__')
    if original not in ('0','1'):raise RuntimeError('Expected explicit AI ISP setting')
    (a.output/'original-config.json').write_text(json.dumps(dict(npu_ai_isp=original))+'\n')
    def interrupt(*_):raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM,interrupt)
    cases=[('baseline-a',False,False,a.seconds),('precollect-b',True,False,a.seconds),
           ('compact-c',True,True,a.seconds),('baseline-d',False,False,a.seconds)]
    if a.long_seconds>0:
        cases += [('baseline-long',False,False,a.long_seconds),('compact-long',True,True,a.long_seconds)]
    io_flags={}
    if a.io_controls:
        cases=[('io-baseline-a',True,True,a.seconds),('preview-b',True,True,a.seconds),
               ('crc-c',True,True,a.seconds),('io-combined-d',True,True,a.seconds)]
        if a.long_seconds>0:
            cases += [('io-baseline-long',True,True,a.long_seconds),('io-combined-long',True,True,a.long_seconds)]
        io_flags={'preview-b':['--preview-after-release'],'crc-c':['--no-roi-crc'],
                  'io-combined-d':['--preview-after-release','--no-roi-crc'],
                  'io-combined-long':['--preview-after-release','--no-roi-crc']}
    if a.deferred_controls:
        cases=[('inline-a',True,True,a.seconds),('deferred-b',True,True,a.seconds),
               ('deferred-c',True,True,a.seconds),('inline-d',True,True,a.seconds)]
        if a.long_seconds>0:
            cases += [('inline-long',True,True,a.long_seconds),('deferred-long',True,True,a.long_seconds)]
        io_flags={name:['--preview-after-release','--no-roi-crc']+(['--defer-preview'] if name.startswith('deferred') else []) for name,_,_,_ in cases}
    if a.fps30_controls:
        cases=[('off-30-a',True,True,a.long_seconds),('off-30-b',True,True,a.long_seconds),('on-30-control',True,True,a.seconds)]
        io_flags={name:['--fps','30','--defer-preview','--no-roi-crc'] for name,_,_,_ in cases}
    if a.cycle_gc_controls:
        cases=[(name,True,True,a.long_seconds) for name in ['gc-on-a','gc-deferred-b','gc-deferred-c','gc-on-d']]
        io_flags={name:['--fps','30','--defer-preview','--no-roi-crc']+(['--defer-cycle-gc'] if name.startswith('gc-deferred') else []) for name,_,_,_ in cases}
    if a.stage_controls:
        cases=[(name,True,True,a.long_seconds) for name in ['plain-a','profile-b','profile-c']]
        io_flags={name:['--fps','30','--defer-preview','--no-roi-crc','--defer-cycle-gc']+(['--stage-profile'] if name.startswith('profile') else []) for name,_,_,_ in cases}
    if a.scheduling_controls:
        cases=[(name,True,True,a.long_seconds) for name in ['plain-a','light-b','nice-c','desktop-d']]
        io_flags={name:['--fps','30','--defer-preview','--no-roi-crc','--defer-cycle-gc']+([] if name=='plain-a' else ['--light-profile'])+(['--consumer-nice','-10'] if name=='nice-c' else []) for name,_,_,_ in cases}
    if a.launcher_controls:
        cases=[(name,True,True,a.long_seconds) for name in ['launcher-on-a','launcher-off-b','launcher-off-c','launcher-on-d']]
        io_flags={name:['--fps','30','--defer-preview','--no-roi-crc','--defer-cycle-gc'] for name,_,_,_ in cases}
    completed=[]
    try:
        err.check_raise(app.set_sys_config_kv('npu','ai_isp','0'))
        if app.get_sys_config_kv('npu','ai_isp','')!='0':raise RuntimeError('Config readback failed')
        if a.fps30_controls:
            with (a.output/'capture-30.log').open('w') as log:
                subprocess.run([sys.executable,str(Path(__file__).with_name('probe_aiisp_capture.py')),
                    '--output',str(a.output/'capture-30'),'--seconds','8','--fps','30',
                    '--exposure-us','8000','--gain','1024'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=100)
        for name,precollect,compact,seconds in cases:
            if a.fps30_controls:
                setting='1' if name=='on-30-control' else '0'
                err.check_raise(app.set_sys_config_kv('npu','ai_isp',setting))
                if app.get_sys_config_kv('npu','ai_isp','')!=setting:raise RuntimeError('Config readback failed')
            command=[sys.executable,str(Path(__file__).with_name('live_glint_pipeline.py')),
                '--output',str(a.output/name),'--seconds',str(seconds),'--preview-hz','5',
                '--library','/root/aim-glint-native-20261121/libaim_white_glint.so',
                '--front-library','/root/aim-live-fast-20261121/libaim_nv21_front.so',
                '--npu-model','/root/aim-real-10mm-intrough-20261118/yolo26-one2many.axmodel',
                '--exposure-us','8000','--gain','1024']
            if precollect:command+=['--precollect']
            if compact:command+=['--compact-trace']
            command+=io_flags.get(name,[])
            print('STARTING',name,flush=True)
            desktop=DesktopNiceScope(10) if a.scheduling_controls and name=='desktop-d' else None
            launcher=LauncherServiceScope() if a.launcher_controls and name.startswith('launcher-off') else None
            try:
                if launcher:launcher.start()
                if desktop:desktop.start()
                with (a.output/f'{name}.log').open('w') as log:
                    subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=seconds+100)
            finally:
                if launcher:
                    restored_launcher=launcher.finish()
                    (a.output/f'{name}-launcher.json').write_text(json.dumps(restored_launcher,indent=2)+'\n')
                if desktop:
                    restored_desktop=desktop.finish()
                    (a.output/f'{name}-desktop.json').write_text(json.dumps(restored_desktop,indent=2)+'\n')
            s=json.loads((a.output/name/'summary.json').read_text())
            completed.append(dict(name=name,frames=s['frames'],hz=s['read_cadence']['hz'],latency_ms=s['source_age_ms']))
            print('FINISHED',json.dumps(completed[-1]),flush=True)
    finally:
        err.check_raise(app.set_sys_config_kv('npu','ai_isp',original))
        restored=app.get_sys_config_kv('npu','ai_isp','__MISSING__')
        (a.output/'restore.json').write_text(json.dumps(dict(original=original,restored=restored,verified=restored==original,completed=completed),indent=2)+'\n')
        if restored!=original:raise RuntimeError('Original AI ISP config not restored')
        print('RESTORED_AI_ISP',restored,flush=True)


if __name__=='__main__':main()
