"""ASCII touchscreen view with optional same-frame ROI pixels and overlays."""
import cv2
import numpy as np
from glint_settings import INTEGER_LIMITS
from roi_geometry import from_settings,ROI_FIELDS

BG=(17,25,37);FG=(230,239,246);DIM=(152,175,194);GREEN=(103,224,169);RED=(245,132,126)
APP_TITLE='AIM  LOW LATENCY'
APP_SUBTITLE='30 FPS | YOLO26 + native glint | AIMO v1'
CPU_PRIORITY_LABEL=None
EXPOSURE_BASELINE_LABEL='8000 us (base)'
GAIN_LABEL='analog request 1024'


def exposure_label(settings):
    value=settings.get('exposure_us')
    return str(value)+' us' if value is not None else EXPOSURE_BASELINE_LABEL


def controls(page,settings):
    light='LIGHT: '+(('ON' if settings['light_enabled'] else 'OFF') if settings.get('_light_known',False) else '? (tap)')
    if page in ('running','running_roi'):return [('stop','STOP / DRAIN',(18,410,292,54)),('light',light,(328,410,294,54))]
    if page in ('last','last_roi'):return [('back','BACK',(18,410,292,54)),('light',light,(328,410,294,54))]
    if page=='confirm':return [('back','CANCEL',(18,410,292,54)),('go','START',(328,410,294,54))]
    s=settings
    if page=='outputs':
        return [('output_enabled','Output: '+('ON' if s['output_enabled'] else 'OFF'),(18,77,604,48)),
            ('bind','Bind: '+s['bind'],(18,135,376,48)),('port','Port: '+str(s['port']),(410,135,212,48)),
            ('max_age_ms','Max age: '+str(s['max_age_ms'])+' ms',(18,193,292,48)),
            ('ack_timeout_ms','ACK wait: '+str(s['ack_timeout_ms'])+' ms',(328,193,294,48)),
            ('back','BACK',(18,410,292,54)),('save','SAVE',(328,410,294,54))]
    if page=='roi':
        return [('roi_x','Left X: '+str(s['roi_x']),(18,77,292,48)),('roi_y','Top Y: '+str(s['roi_y']),(328,77,294,48)),
            ('roi_w','Width: '+str(s['roi_w']),(18,135,292,48)),('roi_h','Height: '+str(s['roi_h']),(328,135,294,48)),
            ('roi_base','BASELINE',(18,193,190,48)),('roi_center','CENTER',(224,193,190,48)),('roi_full','FULL FRAME',(430,193,192,48)),
            ('back','BACK',(18,410,292,54)),('save','SAVE',(328,410,294,54))]
    roi=from_settings(s)
    return [('output','OUTPUT: '+('ON' if s['output_enabled'] else 'OFF')+' >',(18,77,292,48)),
        ('screen','Screen: '+{'dark':'DARK','status':'ROI 1Hz','stats':'STATS'}[s['screen_mode']],(328,77,294,48)),
        ('roi','ROI: (%d,%d) %dx%d >'%tuple(roi),(18,135,604,48)),
        ('seconds','Run: '+(str(s['seconds'])+' s' if s['seconds'] else 'until STOP'),(18,193,292,48)),
        ('preview','Store frames: '+str(s['preview_hz'])+' Hz',(328,193,294,48)),
        ('exposure' if CPU_PRIORITY_LABEL else 'nice',
         ('Exposure: '+exposure_label(s)) if CPU_PRIORITY_LABEL else
         'CPU0 nice: '+('default' if s['producer_nice'] is None else str(s['producer_nice'])),(18,251,292,48)),
        ('last','LAST RUN',(328,251,294,48)),('light',light+' (manual)',(18,309,604,48)),('save','SAVE',(18,410,190,54)),
        ('start','START',(224,410,190,54)),('exit','EXIT',(430,410,192,54))]


def keypad_controls():
    keys=['1','2','3','4','5','6','7','8','9','.','0','<']
    result=[(k,k,(90+(i%3)*156,135+(i//3)*54,144,46)) for i,k in enumerate(keys)]
    return result+[('cancel','CANCEL',(90,367,222,54)),('ok','APPLY',(324,367,222,54))]


def hit(x,y,width,height,buttons):
    x=x*640/width;y=y*480/height
    for action,_,(left,top,w,h) in buttons:
        if left<=x<left+w and top<=y<top+h:return action
    return None


def render(width,height,page,settings,status=None,message='',editing=None,live_preview=None):
    ui=np.full((480,640,3),BG,np.uint8)
    def text(value,x,y,color=FG,size=.55):
        cv2.putText(ui,str(value)[:94],(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    text(APP_TITLE,18,32,GREEN,.78)
    text(APP_SUBTITLE,18,57,DIM,.49)
    buttons=keypad_controls() if editing else controls(page,settings)
    if editing:
        key=editing[0]
        title='IPv4 address' if key=='bind' else key+' ('+str(INTEGER_LIMITS[key][0])+'..'+str(INTEGER_LIMITS[key][1])+')'
        text('Edit '+title,90,88,size=.49)
        text(editing[1] or '_',90,116,GREEN,.7)
        if key in ROI_FIELDS:
            hint='Auto-fit origin when size grows.' if key in ('roi_w','roi_h') else 'Auto-fit size when origin moves.'
            text(hint,90,444,DIM,.48)
    elif page=='home':
        text('Light applies NOW; raw glint / alpha not calibrated.',18,378,DIM,.5)
    elif page=='outputs':
        lines=['Transport: USB network / TCP server',
            'Wire: AIMO v1; 96-byte frames + receiver ACK',
            'Payload: raw glint u/v, state, monotonic timestamps',
            'Ball center / alpha INVALID; read time != exposure',
            'Receiver connects after capture starts. One client.',
            'Next run only. Slow/no peer: omit old observations.']
        for i,line in enumerate(lines):text(line,18,265+i*23,DIM,.49)
    elif page=='roi':
        x,y,w,h=from_settings(settings)
        cv2.rectangle(ui,(18,253),(260,389),(60,80,100),1)
        left,top=18+round(x*242/1920),253+round(y*136/1080)
        right,bottom=18+round((x+w)*242/1920),253+round((y+h)*136/1080)
        cv2.rectangle(ui,(left,top),(right,bottom),GREEN,2)
        for i,line in enumerate(['X [%d, %d)'%(x,x+w),'Y [%d, %d)'%(y,y+h),'Frame: 1920 x 1080','Auto-fit paired origin/size.','Even pixels; min 64x64.','Next run; size affects speed.']):
            text(line,280,268+i*22,DIM,.46)
    elif page=='confirm':
        lines=['Ready: keep the ball inside the configured ROI.',
            '1920x1080; ROI = '+str(tuple(from_settings(settings)))+'.',
            'Exposure '+exposure_label(settings)+'; '+GAIN_LABEL+'; light '+('ON.' if settings['light_enabled'] else 'OFF.'),
            'Output: '+('TCP '+settings['bind']+':'+str(settings['port']) if settings['output_enabled'] else 'disabled'),
            'Max age: '+str(settings['max_age_ms'])+' ms; ACK wait: '+str(settings['ack_timeout_ms'])+' ms.',
            'Screen: '+{'dark':'DARK','status':'ROI live 1Hz','stats':'STATS only'}[settings['screen_mode']]+'; run: '+(str(settings['seconds'])+' s' if settings['seconds'] else 'until STOP/USER'),
            'DARK: touch panel released; use USER key to exit.',
            'ROI shows matching area; STATS shows numbers only.',
            'No receiver: keep tracking; do not queue old results.',
            'Disk logs grow during a run; no rotation yet.']
        for i,line in enumerate(lines):text(line,18,100+i*30,DIM if i>4 else FG,.5)
    elif page in ('running_roi','last_roi'):
        import time
        s=status or {};latest=s.get('latest') or {};counts=s.get('counters') or {}
        selected=live_preview['meta']['crop_xywh'] if live_preview is not None else from_settings(settings)
        text(('SAVED ROI' if page=='last_roi' else 'LIVE ROI')+' (%d,%d) %dx%d | '%tuple(selected)+('not live' if page=='last_roi' else '1 Hz display'),18,80,DIM,.48)
        if live_preview is None:
            cv2.rectangle(ui,(20,90),(619,209),(4,8,12),-1)
            text('Waiting for the first ROI frame...',32,151,DIM,.6)
            text('Initialization takes time; no old frame is substituted.',18,235,DIM,.48)
        else:
            meta=live_preview['meta'];ui[90:210,20:620]=live_preview['rgb']
            age_ms=max(0.,(time.monotonic_ns()-meta['read_ns'])/1e6)
            stale=page!='last_roi' and age_ms>2500
            x,y,w,h=meta['crop_xywh']
            vx,vy,vw,vh=meta.get('image_rect',[0,0,600,120])
            def point(p):return (round(20+vx+(p[0]-x)*vw/w),round(90+vy+(p[1]-y)*vh/h))
            # Clip drawing to the ROI viewport; a detector box can extend
            # outside the crop and must not cover the controls below it.
            tile=ui[90+vy:90+vy+vh,20+vx:20+vx+vw]
            def local(p):
                a,b=point(p);return a-20-vx,b-90-vy
            scene=meta['scene_xyxy'];cv2.rectangle(tile,local(scene[:2]),local(scene[2:]),(210,130,245),1)
            if meta.get('box') is not None:cv2.rectangle(tile,local(meta['box'][:2]),local(meta['box'][2:]),(255,225,80),1)
            if meta.get('glint') is not None:cv2.drawMarker(tile,local(meta['glint']),(80,230,255),cv2.MARKER_CROSS,13,1)
            cv2.rectangle(ui,(20,90),(619,209),RED if stale else GREEN,1)
            age_label='recorded snapshot' if page=='last_roi' else 'read age %.0f ms'%age_ms
            text(('STALE | ' if stale else '')+'View F'+str(meta['frame'])+' / '+meta['state']+' / '+age_label,18,235,RED if stale else FG,.48)
        tracking=s.get('tracking') or {};selected_rate=tracking.get('selected_rate')
        text('Selected: %s  Miss: %s  Hit: %s'%(tracking.get('selected_frames','--'),tracking.get('missing_frames','--'),
             '--' if selected_rate is None else '%.2f%%'%(selected_rate*100)),18,255,FG,.48)
        pixel=latest.get('pixel')
        pixel_text='-- (no current glint)' if pixel is None else '%.2f, %.2f'%tuple(pixel)
        text('Latest glint U/V: '+pixel_text+' px',18,282,GREEN if pixel is not None else DIM,.59)
        text('F%s / %s | LOST: %s frames / %s events'%(latest.get('frame_id','--'),latest.get('state','initializing'),
             tracking.get('lost_frames','--'),tracking.get('loss_events','--')),18,306,FG,.46)
        rate=s.get('result_hz');lat=s.get('mean_read_result_ms')
        text('Result avg: '+('--' if rate is None else '%.2f Hz'%rate)+' | read->result: '+('--' if lat is None else '%.2f ms'%lat),18,329,FG,.46)
        text('Sent / ACK: %s / %s | %s'%(counts.get('sent',0),counts.get('acked',0),'CONNECTED' if s.get('connected') else 'no receiver'),18,352,FG,.46)
        text('Max miss streak: %s f | Error: %s'%(tracking.get('max_missing_streak','--'),s.get('error') or '--'),18,375,DIM,.43)
    else:
        s=status or {};latest=s.get('latest') or {};counts=s.get('counters') or {}
        pixel=latest.get('pixel');pixel_text='--' if pixel is None else '%.2f, %.2f'%tuple(pixel)
        age=s.get('mean_read_result_ms');rate=s.get('result_hz')
        tracking=s.get('tracking') or {}
        lines=[('RUNNING / '+s.get('state','initializing')) if page=='running' else 'LAST RUN / '+s.get('state','no record'),
            'USB: '+('CONNECTED' if s.get('connected') else 'not connected')+'  peer: '+str(s.get('peer') or '--'),
            'Frame: '+str(latest.get('frame_id','--'))+'   lock: '+str(latest.get('state','--')),
            'Raw glint u,v: '+pixel_text,
            'Result avg: '+('--' if rate is None else '%.2f Hz'%rate)+'  read->result avg: '+('--' if age is None else '%.2f ms'%age),
            'Offered / sent / ACK: %s / %s / %s'%(counts.get('offered',0),counts.get('sent',0),counts.get('acked',0)),
            'No peer / replaced / expired: %s / %s / %s'%(counts.get('no_peer',0),counts.get('replaced',0),counts.get('expired',0)),
            'Selected / Miss: %s / %s | LOST frames/events: %s / %s'%(tracking.get('selected_frames','--'),tracking.get('missing_frames','--'),tracking.get('lost_frames','--'),tracking.get('loss_events','--')),
            'Error: '+str(s.get('error') or '--')]
        for i,line in enumerate(lines):text(line,18,96+i*30,GREEN if i==0 else FG,.49)
    if message:text(message,18,466 if editing else (400 if page=='roi' else 395),RED,.46)
    for action,label,(x,y,w,h) in buttons:
        cv2.rectangle(ui,(x,y),(x+w,y+h),(46,65,83),-1)
        cv2.rectangle(ui,(x,y),(x+w,y+h),GREEN if action in ('start','go','ok') else DIM,1)
        text(label,x+12,y+h//2+6,RED if action=='stop' else FG,.54)
    return cv2.resize(ui,(width,height),interpolation=cv2.INTER_AREA),buttons
