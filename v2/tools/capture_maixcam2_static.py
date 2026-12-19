"""Host: collect an isolated batch of full-resolution CAM2 NV21 stills over SSH."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import uuid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='10.6.100.1')
    p.add_argument('--output',type=Path,required=True,help='New local directory')
    p.add_argument('--diameter-mm',type=float,required=True,help='Nominal diameter, not a measured calibration')
    p.add_argument('--distance-mm',type=float,help='Approximate distance reported by operator; omit if unknown')
    p.add_argument('--ball-count',type=int,default=1)
    p.add_argument('--scene',choices=('offtrack','in-trough'),required=True)
    p.add_argument('--ball-absent',action='store_true',help='Label an operator-confirmed empty reference')
    p.add_argument('--count',type=int,default=5)
    p.add_argument('--interval',type=float,default=.5)
    p.add_argument('--warmup-frames',type=int,default=60,help='Discard after opening; still verify AE stability')
    p.add_argument('--lock-auto-exposure',action='store_true')
    p.add_argument('--exposure-us',type=int)
    p.add_argument('--gain',type=int,help='MaixPy gain units; pair with --exposure-us')
    a=p.parse_args()
    if a.count<1 or a.interval<0 or a.warmup_frames<0 or a.diameter_mm<=0 or (a.distance_mm is not None and a.distance_mm<=0) or a.ball_count<1:
        p.error('Invalid physical dimensions or sampling arguments')
    if (a.exposure_us is None)!=(a.gain is None) or (a.exposure_us is not None and (a.exposure_us<=0 or a.gain<=0)):
        p.error('Manual exposure needs both positive --exposure-us and --gain')
    if a.lock_auto_exposure and a.exposure_us is not None:
        p.error('Choose explicit settings or lock-auto-exposure')
    password=os.environ.get('MAIXCAM2_SSH_PASSWORD')
    if not password:
        p.error('Set MAIXCAM2_SSH_PASSWORD')
    import paramiko
    a.output.mkdir(parents=True,exist_ok=False)
    remote='/root/aim_cam2/static-'+uuid.uuid4().hex[:12]
    session=dict(host_capture_start_utc=datetime.now(timezone.utc).isoformat(),
                 ball_nominal_diameter_mm=a.diameter_mm,ball_measured_diameter_mm=None,
                 operator_approx_distance_mm=a.distance_mm,distance_reference='unspecified',
                 scene=a.scene,motion='operator reports fixed setup; static validation only',
                 ball_present=not a.ball_absent,
                 ball_count=0 if a.ball_absent else a.ball_count,
                 requested_exposure_us=a.exposure_us,requested_gain=a.gain,
                 requested_warmup_frames=a.warmup_frames,
                 requested_exposure_lock=a.lock_auto_exposure,
                 dataset_split='unassigned; keep entire session together',remote_root=remote)
    with paramiko.SSHClient() as c:
        c.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
        c.connect(a.host,username='root',password=password,look_for_keys=False,allow_agent=False,timeout=5)
        with c.open_sftp() as sf:
            sf.mkdir(remote)
            sf.put(str(Path(__file__).with_name('maixcam2_capture.py')),remote+'/capture.py')
        command=('python3 -u '+shlex.quote(remote+'/capture.py')+' stills --mode 1080p --count '+str(a.count)+
                 ' --warmup-frames '+str(a.warmup_frames)+
                 ' --interval '+str(a.interval)+' --output '+shlex.quote(remote+'/frames')+' 2>&1')
        if a.lock_auto_exposure:
            command=command.removesuffix(' 2>&1')+' --lock-auto-exposure 2>&1'
        if a.exposure_us is not None:
            command=command.removesuffix(' 2>&1')+' --exposure-us '+str(a.exposure_us)+' --gain '+str(a.gain)+' 2>&1'
        _,stdout,_=c.exec_command(command,timeout=180)
        log=stdout.read()
        (a.output/'capture.log').write_bytes(log)
        print(log.decode(errors='replace')[-2200:],flush=True)
        if stdout.channel.recv_exit_status():
            raise RuntimeError('Capture failed; see capture.log')
        with c.open_sftp() as sf:
            children=sf.listdir(remote+'/frames')
            if len(children)!=1:
                raise RuntimeError('Expected one isolated capture directory')
            source=remote+'/frames/'+children[0]
            session['remote_frames']=source
            for entry in sf.listdir_attr(source):
                if entry.filename.endswith(('.nv21','.json','.csv')):
                    sf.get(source+'/'+entry.filename,str(a.output/entry.filename))
    meta=json.loads((a.output/'capture.json').read_text(encoding='utf-8'))
    assert meta['completed'] and meta['recorded']==a.count
    assert meta['delivered_size']==[1920,1080]
    session['host_capture_end_utc']=datetime.now(timezone.utc).isoformat()
    (a.output/'session.json').write_text(json.dumps(session,indent=2)+'\n',encoding='utf-8')
    print('CAPTURED',a.output,flush=True)


if __name__=='__main__':
    main()
