"""Official SDK-only camera cadence probe; read timestamps are not exposure."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,json,time
from pathlib import Path
import cv2,numpy as np
from camera_controls import configure_capture


def stats(values):
    return dict(zip(('p50','p95','max'),map(float,np.percentile(values,[50,95,100]))))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=float,default=8.)
    p.add_argument('--fps',type=int,choices=(30,60),default=60)
    p.add_argument('--cpu',type=int,choices=[0,1])
    p.add_argument('--exposure-us',type=int,default=8000)
    p.add_argument('--gain',type=int,default=1024)
    p.add_argument('--auto-exposure',action='store_true',help='Control case: retain camera auto exposure/gain')
    a=p.parse_args()
    if a.seconds<=0 or a.exposure_us<=0 or a.gain<=0:raise ValueError('Positive settings required')
    a.output.mkdir(exist_ok=False,parents=True)
    if a.cpu is not None:os.sched_setaffinity(0,{a.cpu})
    cv2.setNumThreads(1)
    from maix import app,camera,image,gpio,pinmap,err,sys as maix_sys
    pin=next(s.split('=',1)[1] for s in Path('/boot/board').read_text().splitlines() if s.startswith('cam_light_io='))
    if pin!='B25':raise RuntimeError(('Unexpected lamp pin',pin))
    err.check_raise(pinmap.set_pin_function(pin,'GPIO'+pin))
    lamp=gpio.GPIO(pin,gpio.Mode.OUT);lamp.value(1)
    if lamp.value()!=1:raise RuntimeError('Lamp readback failed')
    cam=None
    def counters():
        return {s:Path('/proc/ax_proc',s).read_text() for s in ('vin/statistics','ivps')}
    try:
        cam=camera.Camera(1920,1080,image.Format.FMT_YVU420SP,fps=a.fps,buff_num=3)
        cam.skip_frames(60)
        configure_capture(cam,a.fps,None if a.auto_exposure else a.exposure_us,None if a.auto_exposure else a.gain)
        if a.auto_exposure and a.fps==60:cam.skip_frames(15)
        info=dict(ai_isp_config=app.get_sys_config_kv('npu','ai_isp','__MISSING__'),
                  ai_isp_workmode=cam.get_aiisp_workmode(),source_size=[cam.width(),cam.height()],
                  exposure_us=cam.exposure(),gain=cam.gain(),ae_mode=str(cam.exp_mode()),awb_mode=str(cam.awb_mode()),controlled_exposure=not a.auto_exposure,
                  requested_fps=a.fps,fps_control='constructor_channel_rate',sdk_fps=cam.fps(),actual_buff_num=cam.buff_num(),affinity=sorted(os.sched_getaffinity(0)),
                  light_pin=pin,light_before=lamp.value(),memory_before=maix_sys.memory_info(),timestamp_reference='SDK camera.read return, not exposure')
        before=counters();rows=[];cpu=time.process_time_ns();start=time.monotonic_ns();deadline=start+round(a.seconds*1e9)
        while time.monotonic_ns()<deadline:
            t0=time.monotonic_ns();frame=cam.read(block=True,block_ms=500);t1=time.monotonic_ns()
            if frame is None or (frame.width(),frame.height())!=(1920,1080):raise RuntimeError('Capture timeout or mode change')
            rows.append(dict(read_ns=t1,read_call_ms=(t1-t0)/1e6))
        elapsed=(time.monotonic_ns()-start)/1e9;cpu_ms=(time.process_time_ns()-cpu)/1e6
        after=counters();info.update(light_after=lamp.value(),ai_isp_workmode_after=cam.get_aiisp_workmode(),memory_after=maix_sys.memory_info())
        # Image/format access and all disk writes are outside the timed loop.
        raw=np.frombuffer(frame.to_bytes(copy=False),np.uint8).reshape(1620,1920)
        cv2.imwrite(str(a.output/'last-frame.png'),cv2.cvtColor(raw,cv2.COLOR_YUV2BGR_NV21))
        intervals=np.diff([r['read_ns'] for r in rows])/1e6
        result=dict(config=info,frames=len(rows),elapsed_s=elapsed,read_hz=(len(rows)-1)*1e9/(rows[-1]['read_ns']-rows[0]['read_ns']),
                    read_call_ms=stats([r['read_call_ms'] for r in rows]),interval_ms=stats(intervals),cpu_ms=cpu_ms,
                    before=before,after=after,exposure_timestamps_available=False)
        (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        (a.output/'rows.json').write_text(json.dumps(rows,indent=2)+'\n')
        print('COMPLETED',json.dumps({k:result[k] for k in ('frames','read_hz','read_call_ms','interval_ms')}),flush=True)
    finally:
        if cam:cam.close()
        lamp.value(1)


if __name__=='__main__':main()
