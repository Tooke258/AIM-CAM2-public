"""Touch controller. Capture stays on the main thread for Maix/signals."""
import gc
import json
import os
from pathlib import Path
import threading
import time
import traceback
from glint_settings import load,save,validate,apply_edit,OUTPUT_EDIT_FIELDS,EXPOSURE_OPTIONS
from roi_geometry import DEFAULT_ROI,ROI_FIELDS,from_settings


def read_json(path):
    if path is None:return {}
    try:return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError,ValueError):return {}


def run(data_root,capture):
    from maix import app,display,image,touchscreen
    from glint_panel_view import render,hit
    from camera_light import get_light
    from roi_screen_preview import read_preview
    import cv2
    cv2.setNumThreads(1)
    data_root=Path(data_root);path=data_root/'settings.json'
    settings,message=load(path);message=message or ''
    disp=touch=None;page='home';editing=None;last_status={};last_preview=None;down=False
    active_session=[None];light_ready=[False];drawn_page=[None]

    def set_light(enabled,reason='manual',persist=True):
        actual=get_light().value(bool(enabled));light_ready[0]=True
        settings['light_enabled']=bool(actual);settings['_light_known']=True
        if persist:save(path,settings)
        event=dict(monotonic_ns=time.monotonic_ns(),enabled=bool(actual),readback=actual,reason=reason)
        event_path=(active_session[0]/'light-events.jsonl') if active_session[0] else data_root/'panel-light-events.jsonl'
        event_path.parent.mkdir(parents=True,exist_ok=True)
        with event_path.open('a',encoding='utf-8') as f:f.write(json.dumps(event)+'\n')

    def toggle_light():
        # Serialize with the capture's initialization using the shared owner.
        # If the current status is unknown, request the saved desired state.
        enabled=not settings['light_enabled'] if settings.get('_light_known') else settings['light_enabled']
        try:set_light(enabled)
        except Exception:
            settings['_light_known']=False
            raise

    def open_panel():
        nonlocal disp,touch,down
        disp=display.Display();touch=touchscreen.TouchScreen();disp.set_backlight(50);down=False

    def close_panel():
        nonlocal disp,touch
        try:
            if touch:touch.close()
        finally:
            touch=None
            if disp:
                try:disp.set_backlight(0)
                finally:disp.close();disp=None
            gc.collect()

    def draw(active,status=None,note='',edit=None,preview=None):
        if active=='last_roi' and preview is None:preview=last_preview
        pixels,buttons=render(disp.width(),disp.height(),active,settings,status,note,edit,live_preview=preview)
        disp.show(image.from_bytes(disp.width(),disp.height(),image.Format.FMT_RGB888,pixels.tobytes()))
        if drawn_page[0]!=active:
            data_root.mkdir(parents=True,exist_ok=True)
            ready=dict(pid=os.getpid(),page=active,draw_completed_ns=time.monotonic_ns(),
                       light_enabled=settings['light_enabled'],light_readback_known=settings.get('_light_known',False))
            temporary=data_root/'panel-state.tmp';temporary.write_text(json.dumps(ready)+'\n',encoding='utf-8')
            temporary.replace(data_root/'panel-state.json');drawn_page[0]=active
        return buttons

    def pressed(buttons):
        nonlocal down
        x,y,p=touch.read();action=hit(x,y,disp.width(),disp.height(),buttons) if p and not down else None
        down=bool(p);return action

    def last_run():
        previous=read_json(data_root/'last-run.json').get('path')
        return read_json(Path(previous)/'capture/result-status.json') if previous else {}

    def execute():
        nonlocal last_status,last_preview,message,down
        settings_valid=validate(settings);save(path,settings_valid)
        stop=threading.Event();ui_done=threading.Event();status_path=[None];ui_error=[]
        def on_created(destination):
            status_path[0]=destination/'capture/result-status.json';active_session[0]=destination
        def report_ui_error(error,stage):
            detail=dict(pid=os.getpid(),monotonic_ns=time.monotonic_ns(),stage=stage,
                        error=repr(error),traceback=traceback.format_exc())
            if len(ui_error)<4:ui_error.append(detail)
            target=(active_session[0] or data_root)/'ui-error.json'
            try:target.write_text(json.dumps(detail,indent=2)+'\n',encoding='utf-8')
            except OSError:pass
            print('UI_ERROR '+json.dumps(detail),flush=True)
        def monitor():
            last_draw=-10.;buttons=[];light_note='';note='Initializing; STOP waits for startup/current frame.'
            while not ui_done.is_set() and not app.need_exit():
                if time.monotonic()-last_draw>=1:
                    stage='status_read'
                    try:
                        status=read_json(status_path[0])
                        if status.get('generated_ns') and time.monotonic_ns()-status['generated_ns']>3_000_000_000:
                            note='Status file is stale; capture may be initializing/draining.'
                        elif stop.is_set():note='Stopping / draining. Keep the device powered.'
                        else:note=light_note or 'Raw glint only. STOP drains; USER exits App.'
                        preview=None
                        if settings_valid['screen_mode']=='status' and status_path[0]:
                            try:preview=read_preview(status_path[0].with_name('roi-screen.bin'))
                            except (OSError,ValueError,KeyError):pass
                            preview_error=read_json(status_path[0].with_name('roi-screen-status.json')).get('error')
                            if preview_error:note='ROI preview failed: '+str(preview_error)
                        active='running_roi' if settings_valid['screen_mode']=='status' else 'running'
                        stage='render_and_display'
                        buttons=draw(active,status,note,preview=preview)
                    except Exception as error:
                        report_ui_error(error,stage)
                        # A display/preview failure must not stop measurement.
                        # Keep the controls available via a numeric fallback.
                        try:buttons=draw('running',{},'ROI display error; details saved in ui-error.json')
                        except Exception as fallback:report_ui_error(fallback,'fallback_display')
                    last_draw=time.monotonic()
                try:
                    action=pressed(buttons)
                    if action=='stop':stop.set();last_draw=-10.
                    elif action=='light':
                        try:toggle_light();light_note='Body light changed; GPIO readback verified.'
                        except Exception as error:light_note='Light failed: '+str(error)
                        last_draw=-10.
                except Exception as error:
                    report_ui_error(error,'touch_read')
                    ui_done.wait(.5)
                ui_done.wait(.03)
        status_mode=settings_valid['screen_mode']!='dark';worker=None;destination=None
        try:
            if status_mode:
                # Show the ROI placeholder on the main thread before camera
                # initialization and before handing Display to the UI worker.
                active='running_roi' if settings_valid['screen_mode']=='status' else 'running'
                draw(active,{},'Initializing camera / NPU; waiting for ROI frames.')
                down=True
                worker=threading.Thread(target=monitor,name='aim-status-ui',daemon=True);worker.start()
            else:close_panel()
            destination=capture(settings_valid,stop,on_created)
            message='Run finished; raw glint / alpha not calibrated.'
        except Exception as error:
            report_ui_error(error,'capture_or_start')
            message='Run failed: '+str(error)
        finally:
            ui_done.set()
            if worker:
                # Display.show can be a blocking SDK call. Never close or
                # reopen the Display while the UI thread still owns it.
                worker.join()
            if status_mode:close_panel()
            if ui_error:message='UI error recorded: '+ui_error[-1]['error']
            last_status=read_json(status_path[0]) if status_path[0] else {}
            last_preview=None
            if status_path[0]:
                try:last_preview=read_preview(status_path[0].with_name('roi-screen.bin'))
                except (OSError,ValueError,KeyError):pass
            active_session[0]=None
            if not app.need_exit():open_panel()

    open_panel();dirty=True;buttons=[]
    try:set_light(settings['light_enabled'],'panel_open',persist=False)
    except Exception as error:settings['_light_known']=False;message='Light unavailable: '+str(error)
    try:
        while not app.need_exit():
            if dirty:buttons=draw(page,last_status,message,editing);dirty=False
            action=pressed(buttons)
            if action:
                dirty=True
                try:
                    if editing:
                        key,value=editing
                        if action=='cancel':editing=None;message=''
                        elif action=='ok':
                            known=settings.get('_light_known',False)
                            before=from_settings(settings)
                            settings=apply_edit(settings,key,value);settings['_light_known']=known
                            editing=None
                            if key in ROI_FIELDS:
                                after=from_settings(settings);x,y,w,h=after
                                changed=[name for name,a,b in zip(ROI_FIELDS,before,after) if a!=b and name!=key]
                                message=('Auto-fit; ' if changed else '')+'ROI (%d,%d) %dx%d; right=%d bottom=%d.'%(x,y,w,h,x+w,y+h)
                            else:message='Changed; SAVE or START to persist.'
                        elif action=='<':editing=(key,value[:-1])
                        elif len(value)<15 and action in '0123456789.':editing=(key,value+action)
                    elif action=='exit':break
                    elif action=='back':page='home';message=''
                    elif action=='start':page='confirm';message=''
                    elif action=='go':execute();page='last_roi' if last_preview is not None else 'last'
                    elif action=='last':
                        last_status=last_run();last_preview=None
                        previous=read_json(data_root/'last-run.json').get('path')
                        if previous:
                            try:last_preview=read_preview(Path(previous)/'capture/roi-screen.bin')
                            except (OSError,ValueError,KeyError):pass
                        page='last_roi' if last_preview is not None else 'last';message='Last run; recorded image, not live.'
                    elif action=='save':save(path,settings);message='Settings saved.'
                    elif action=='light':toggle_light();message='Light changed now; readback verified and choice saved.'
                    elif action=='output':page='outputs';message='Changes apply next run. SAVE to persist.'
                    elif action=='roi':page='roi';message='Even pixels only. Changes apply to the next run.'
                    elif action in ('roi_base','roi_full','roi_center'):
                        if action=='roi_base':values=list(DEFAULT_ROI)
                        elif action=='roi_full':values=[0,0,1920,1080]
                        else:
                            _,_,w,h=from_settings(settings);values=[((1920-w)//4)*2,((1080-h)//4)*2,w,h]
                        candidate=dict(settings);candidate.update(zip(ROI_FIELDS,values));known=settings.get('_light_known',False)
                        settings=validate(candidate);settings['_light_known']=known;message='ROI updated. SAVE or START to persist.'
                    elif action=='output_enabled':settings['output_enabled']=not settings['output_enabled']
                    elif action=='screen':
                        modes=['dark','status','stats'];settings['screen_mode']=modes[(modes.index(settings['screen_mode'])+1)%len(modes)]
                    elif action in OUTPUT_EDIT_FIELDS+ROI_FIELDS:editing=(action,str(settings[action]));message='Use < to erase.'
                    elif action in ('seconds','preview','nice','exposure'):
                        key,values={'seconds':('seconds',[30,60,120,300,0]),'preview':('preview_hz',[0,1,2,5]),'nice':('producer_nice',[None,0,-10]),'exposure':('exposure_us',EXPOSURE_OPTIONS)}[action]
                        old=settings[key];settings[key]=values[(values.index(old)+1)%len(values)] if old in values else values[0]
                        if action=='exposure':message='Exposure applies next run. SAVE or START to persist.'
                except (OSError,ValueError,TypeError,RuntimeError) as error:message=str(error)
            time.sleep(.03)
    finally:
        try:
            if light_ready[0]:
                # Power down on App exit; leave the saved choice for next open.
                get_light().value(False)
        finally:close_panel()
