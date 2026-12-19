"""Independent camera viewfinder. Importing this module does not open hardware."""
import argparse,hashlib,json,math,os,shlex,signal,sys,time,traceback
from pathlib import Path
from collections import deque
ROOT=Path(__file__).resolve().parent
if not (ROOT/'roi_geometry.py').exists():
    sys.path[:0]=[str(ROOT.parent/'tools'),str(ROOT.parent/'maixcam2_glint_app')]
from preview_core import Viewport,VIEW,selection,save_roi
from roi_geometry import ROI_FIELDS,DEFAULT_ROI,from_settings
from glint_settings import load,apply_edit
import preview_ui

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8');temporary.replace(path)

def verify_assets():
    if not (ROOT/'manifest.json').exists():raise RuntimeError('App manifest missing')
    for name,digest in json.loads((ROOT/'manifest.json').read_text())['files'].items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError('App asset mismatch: '+name)

def arguments(argv,start_param=''):
    clean=[s for s in argv if s.strip()]
    if not clean:clean=shlex.split(start_param)
    elif len(clean)==1 and ' ' in clean[0]:clean=shlex.split(clean[0])
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-seconds',type=float,default=0)
    parser.add_argument('--smoke-script',action='store_true')
    parser.add_argument('--settings-path',type=Path,default=Path('/maixapp/share/aim_glint_30/settings.json'))
    parser.add_argument('--data-root',type=Path,default=Path('/maixapp/share/aim_viewfinder'))
    args=parser.parse_args(clean)
    if not math.isfinite(args.smoke_seconds) or not 0<=args.smoke_seconds<=3600:parser.error('smoke duration must be 0..3600 seconds')
    if args.smoke_script and not args.smoke_seconds:parser.error('smoke script requires a finite duration')
    return args

def run(args):
    import cv2,numpy as np,fcntl
    from maix import app,camera,display,image,touchscreen,err
    from camera_light import get_light
    from glint_panel_view import hit as editor_hit
    cv2.setNumThreads(1);app.set_app_id('aim_viewfinder');app.set_exit_flag(False)
    stopped=[False]
    def stop(*_):stopped[0]=True
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
    args.data_root.mkdir(parents=True,exist_ok=True)
    session=args.data_root/('session-'+str(time.monotonic_ns()));session.mkdir()
    settings,note=load(args.settings_path);saved_roi=from_settings(settings)
    view=Viewport();page='preview';editing=None;box_mode=False;gesture=None;down=False
    note=note or 'Drag to pan. BOX selects ROI; SAVE applies to tracking.';note_until=time.monotonic()+5
    initial_isp=None;initial_light=None;light=None;source=preview=disp=touch=lock=None
    presented=0;read_count=0;times=deque(maxlen=600);fps=0.;last_status=last_chrome=0.
    cache=None;editor_buttons=[];applied=None;settling=0;window_at=0.;smoke_done=set()
    stats=dict(app_id='aim_viewfinder',pid=os.getpid(),requested_fps=60,source_size=[1920,1080],
        preview_size=[640,360],preview_format='RGB888',settings_path=str(args.settings_path),
        started_ns=time.monotonic_ns(),zoom_events=[],settings_written=False)
    started=time.monotonic();canvas=np.zeros((480,640,3),np.uint8)
    def notice(text):
        nonlocal note,note_until,last_chrome
        note=str(text);note_until=time.monotonic()+4;last_chrome=0
    def save():
        nonlocal saved_roi
        changed=save_roi(args.settings_path,from_settings(settings));saved_roi=from_settings(settings)
        stats['settings_written'] |= changed;notice('ROI saved to AIM tracking. Other settings preserved.')
    def action(name):
        nonlocal page,box_mode,editing,settings,last_chrome,fps
        old_page=page
        if name=='plus':view.step(1)
        elif name=='minus':view.step(-1)
        elif name=='full':view.full()
        elif name=='fit':view.fit_roi(from_settings(settings))
        elif name=='box':box_mode=not box_mode;notice('Drag a new ROI box.' if box_mode else 'Drag to pan; tap to center zoom.')
        elif name=='light':light.value(not bool(light.value()));notice('Body lamp '+('ON' if light.value() else 'OFF'))
        elif name=='roi':page='roi';editing=None
        elif name=='save':save()
        elif name=='exit':
            if from_settings(settings)!=saved_roi:page='exit'
            else:stopped[0]=True
        elif name=='discard':stopped[0]=True
        elif name=='save_exit':save();stopped[0]=True
        elif name=='back':page='preview';editing=None
        if page!=old_page:times.clear();fps=0.
        last_chrome=0
    def input_event(x,y,pressed):
        nonlocal down,gesture,settings,editing,page,last_chrome
        if pressed and not down:
            if page=='preview':
                name=preview_ui.hit(x,y)
                if name:action(name)
                elif view.source(x,y) is not None:
                    gesture=dict(start=[x,y],last=[x,y],window=list(applied or view.window()),box=box_mode)
            elif page=='roi':
                name=editor_hit(x,y,640,480,editor_buttons)
                if editing:
                    if name=='cancel':editing=None
                    elif name=='ok':
                        try:settings=apply_edit(settings,editing[0],editing[1]);editing=None;notice('Draft ROI updated; SAVE applies it.')
                        except (ValueError,TypeError) as error:notice(error)
                    elif name=='<':editing=(editing[0],editing[1][:-1])
                    elif name and name.isdigit() and len(editing[1])<5:editing=(editing[0],editing[1]+name)
                elif name in ROI_FIELDS:editing=(name,'')
                elif name=='roi_base':settings.update(zip(ROI_FIELDS,DEFAULT_ROI))
                elif name=='roi_center':
                    _,_,w,h=from_settings(settings);settings.update(roi_x=((1920-w)//4)*2,roi_y=((1080-h)//4)*2)
                elif name=='roi_full':settings.update(zip(ROI_FIELDS,[0,0,1920,1080]))
                elif name in ('back','save'):action(name)
                last_chrome=0
            elif page=='exit' and 60<=x<580:
                if 180<=y<240:action('save_exit')
                elif 260<=y<320:action('discard')
                elif 340<=y<400:action('back')
        if pressed and gesture:
            gesture['last']=[x,y]
            if not gesture['box']:view.pan(gesture['window'],x-gesture['start'][0],y-gesture['start'][1])
        if not pressed and down and gesture:
            first=gesture['start'];last=gesture['last'];distance=abs(first[0]-last[0])+abs(first[1]-last[1])
            if gesture['box']:
                if distance>=8:
                    roi=selection(view.source(*first,window=gesture['window'],clamp=True),view.source(*last,window=gesture['window'],clamp=True))
                    settings.update(zip(ROI_FIELDS,roi));notice('ROI draft selected. SAVE applies to tracking.')
                else:notice('Drag a rectangle, or use ROI > for exact values.')
            elif distance<8:view.focus=view.source(*first,window=gesture['window'],clamp=True)
            gesture=None;last_chrome=0
        down=bool(pressed)
    try:
        verify_assets()
        disp=display.Display();touch=touchscreen.TouchScreen();disp.set_backlight(50)
        if (disp.width(),disp.height())!=(640,480):raise RuntimeError('This viewfinder needs a 640x480 touch display')
        boot=preview_ui.chrome(saved_roi,1,0,False,False,False,'Initializing 60 FPS camera...')
        disp.show(image.from_bytes(640,480,image.Format.FMT_RGB888,boot.tobytes()))
        lock_path=Path('/maixapp/share/aim_glint_30/.capture.lock');lock_path.parent.mkdir(parents=True,exist_ok=True)
        lock=lock_path.open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        initial_isp=app.get_sys_config_kv('npu','ai_isp','__MISSING__')
        if initial_isp not in ('0','1'):raise RuntimeError('Expected explicit AI ISP setting')
        light=get_light();initial_light=light.value()
        err.check_raise(app.set_sys_config_kv('npu','ai_isp','0'))
        source=camera.Camera(1920,1080,image.Format.FMT_YVU420SP,fps=60,buff_num=2)
        source.exp_mode(camera.AeMode.Manual)
        source.skip_frames(60)
        source.exposure(8000);source.gain(1024);source.skip_frames(15)
        if abs(source.exposure()-8000)>100:raise RuntimeError('Preview exposure readback mismatch')
        stats.update(exposure_us=source.exposure(),requested_analog_gain=1024,
            reported_system_gain=source.gain(),exposure_mode=str(source.exp_mode()))
        preview=source.add_channel(640,360,image.Format.FMT_RGB888,fps=60,buff_num=2)
        started=time.monotonic();stats['ready_ns']=time.monotonic_ns()
        while not stopped[0] and not app.need_exit():
            now=time.monotonic();elapsed=now-started
            if args.smoke_seconds and elapsed>=args.smoke_seconds:break
            if args.smoke_script:
                sequence=[(2,'light'),(3,'plus'),(4,'light'),(6,'plus'),(9,'fit'),(12,'roi'),
                    (15,'back'),(18,'box'),(19,'smoke_draw'),(21,'box'),(22,'save'),(24,'full'),(26,'roi'),(28,'back')]
                for at,name in sequence:
                    if elapsed>=at and at not in smoke_done:
                        if name=='smoke_draw':
                            input_event(100,130,True);input_event(520,380,True);input_event(520,380,False)
                        else:action(name)
                        smoke_done.add(at)
            x,y,pressed=touch.read();input_event(x,y,pressed)
            desired=view.window()
            if desired!=applied and (not gesture or gesture['box'] or now-window_at>=.08):
                err.check_raise(preview.set_windowing(desired));applied=desired;settling=4;window_at=now
                stats['zoom_events'].append(dict(elapsed_s=elapsed,window=desired))
                times.clear();fps=0.;last_chrome=0
            frame=preview.read(block=True,block_ms=500);read_count+=1
            if frame is None:raise RuntimeError('Preview camera read timeout')
            if (frame.width(),frame.height())!=(640,360):raise RuntimeError('Preview dimensions changed')
            if settling:settling-=1;del frame;continue
            roi=from_settings(settings);dirty=roi!=saved_roi
            active_note=note if now<note_until else ''
            if page=='preview':
                if cache is None or now-last_chrome>=.25:
                    cache=preview_ui.chrome(roi,1920/applied[2],fps,bool(light.value()),dirty,box_mode,active_note);last_chrome=now
                np.copyto(canvas,cache)
                canvas[60:420]=np.frombuffer(frame.to_bytes(copy=False),np.uint8).reshape(360,640,3)
                drag=None
                if gesture and gesture['box']:
                    drag=[view.source(*gesture[key],window=gesture['window'],clamp=True) for key in ('start','last')]
                preview_ui.overlay(canvas,view,roi,drag,window=applied)
            elif page=='roi':canvas,editor_buttons=preview_ui.editor(settings,message=active_note,editing=editing)
            else:
                canvas=np.full((480,640,3),preview_ui.BG,np.uint8)
                cv2.putText(canvas,'Unsaved ROI changes',(85,90),cv2.FONT_HERSHEY_SIMPLEX,.8,preview_ui.FG,1)
                for label,yy in [('SAVE AND EXIT',180),('EXIT WITHOUT SAVING',260),('BACK TO PREVIEW',340)]:
                    cv2.rectangle(canvas,(60,yy),(580,yy+60),(46,65,83),-1)
                    cv2.putText(canvas,label,(90,yy+38),cv2.FONT_HERSHEY_SIMPLEX,.7,preview_ui.FG,1)
            del frame
            err.check_raise(disp.show(image.from_bytes(640,480,image.Format.FMT_RGB888,canvas.tobytes())))
            presented+=1
            if page=='preview':
                times.append(time.monotonic_ns())
                if len(times)>1 and times[-1]-times[0]>=500_000_000:
                    fps=(len(times)-1)*1e9/(times[-1]-times[0])
            if now-last_status>=1:
                state=dict(pid=os.getpid(),generated_ns=time.monotonic_ns(),page=page,roi=roi,saved_roi=saved_roi,
                    dirty=dirty,window=applied,preview_hz=fps,displayed_frames=presented,reads=read_count,
                    lamp_on=bool(light.value()),ready=True,session=str(session))
                write_json(args.data_root/'state.json',state);last_status=now
                if args.smoke_script:
                    with (session/'status.jsonl').open('a',encoding='utf-8') as log:log.write(json.dumps(state)+'\n')
                    cv2.imwrite(str(session/('screen-'+str(int(elapsed))+'.jpg')),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
        stats.update(completed=True,displayed_frames=presented,reads=read_count,last_preview_hz=fps,final_roi=from_settings(settings),saved_roi=saved_roi)
    except BaseException as error:
        stats.update(completed=False,error=repr(error),traceback=traceback.format_exc());write_json(args.data_root/'error.json',stats)
        if disp and not args.smoke_seconds:
            canvas=np.full((480,640,3),preview_ui.BG,np.uint8)
            for i,line in enumerate(['Preview could not start.',str(error)[:66],'Exit other camera apps, then reopen.','Tap screen to return to desktop.']):
                cv2.putText(canvas,line,(18,100+i*60),cv2.FONT_HERSHEY_SIMPLEX,.5,preview_ui.FG,1)
            disp.show(image.from_bytes(640,480,image.Format.FMT_RGB888,canvas.tobytes()))
            while not stopped[0] and not app.need_exit():
                if touch and touch.read()[2]:break
                time.sleep(.05)
        print(traceback.format_exc(),flush=True)
    finally:
        for name,obj in [('preview',preview),('source',source),('touch',touch),('display',disp)]:
            if obj:
                try:obj.close()
                except Exception as error:stats[name+'_close_error']=repr(error)
        if light is not None and initial_light is not None:light.value(initial_light);stats['light_restored']=light.value()==initial_light
        if initial_isp in ('0','1'):
            err.check_raise(app.set_sys_config_kv('npu','ai_isp',initial_isp));stats['ai_isp_restored']=app.get_sys_config_kv('npu','ai_isp','__MISSING__')==initial_isp
        if lock:lock.close()
        stats['finished_ns']=time.monotonic_ns();write_json(session/'summary.json',stats)
        write_json(args.data_root/'last-run.json',dict(path=str(session),completed=stats.get('completed',False)))
    return stats

if __name__=='__main__':
    from maix import app
    run(arguments(sys.argv[1:],app.get_start_param()))
