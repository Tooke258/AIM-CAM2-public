"""Isolated SSH checkerboard capture with live PC corner diagnostics.

Only raw NV21 files enter the image root. Annotated previews live separately.
No intrinsics are fitted or qualified during capture; pose diversity comes later.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import uuid
import cv2
import numpy as np
from checkerboard_observations import detect_checkerboard


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='10.6.100.1');p.add_argument('--output',type=Path,required=True)
    p.add_argument('--square-mm',type=float,required=True);p.add_argument('--count',type=int,default=30)
    p.add_argument('--interval',type=float,default=3.);p.add_argument('--warmup-frames',type=int,default=60)
    p.add_argument('--minimum-grid',nargs=2,type=int,default=[4,3]);p.add_argument('--minimum-corners',type=int,default=20)
    p.add_argument('--moving-subject',choices=('camera','board'),default='camera',help='Which object changes pose relative to the other; optics stay fixed')
    scene=p.add_mutually_exclusive_group(required=True)
    scene.add_argument('--scene-confirmed',action='store_true',help='Operator has confirmed the current camera/checkerboard setup')
    scene.add_argument('--diagnostic',action='store_true',help='Unverified scene, at most 3 frames, excluded from calibration')
    a=p.parse_args()
    if not np.isfinite(a.square_mm) or a.square_mm<=0 or a.count<1 or not np.isfinite(a.interval) or a.interval<0 or a.warmup_frames<0 or min(a.minimum_grid)<3 or a.minimum_corners<12:
        p.error('Invalid checkerboard capture parameters')
    if a.diagnostic and a.count>3:p.error('Unverified-scene diagnostics are limited to 3 frames')
    password=os.environ.get('MAIXCAM2_SSH_PASSWORD')
    if not password:p.error('Set MAIXCAM2_SSH_PASSWORD')
    import paramiko
    a.output.mkdir(parents=True,exist_ok=False);(a.output/'overlays').mkdir();cv2.setNumThreads(1)
    remote='/root/aim_cam2/checker-'+uuid.uuid4().hex[:12];script=Path(__file__).with_name('maixcam2_capture.py')
    session=dict(host_start_utc=datetime.now(timezone.utc).isoformat(),scene='operator-confirmed checkerboard' if a.scene_confirmed else 'unverified diagnostic',square_mm=a.square_mm,
        scene_operator_confirmed=a.scene_confirmed,usable_for_camera_calibration=a.scene_confirmed,
        usable_for_accuracy_or_repeatability=a.scene_confirmed,
        square_size_source='operator-reported measurement',moving_subject=a.moving_subject if a.scene_confirmed else 'not_verified',
        camera_pose_operator_fixed=(a.moving_subject=='board') if a.scene_confirmed else None,optics_focus_operator_fixed=True if a.scene_confirmed else None,
        shared_board_origin_known=False,board_flatness_independently_verified=False,remote_root=remote,
        exposure_timestamp_valid=False,capture_script_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
        corner_detector_sha256=hashlib.sha256(Path(__file__).with_name('checkerboard_observations.py').read_bytes()).hexdigest(),
        host_capture_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),opencv_version=cv2.__version__,
        dataset_role='calibration_candidates_not_yet_pose_screened' if a.scene_confirmed else 'unverified_scene_diagnostic_only',minimum_grid=a.minimum_grid,minimum_corners=a.minimum_corners)
    log=[];observations=[];failure=None
    try:
        with paramiko.SSHClient() as client:
            client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
            client.connect(a.host,username='root',password=password,look_for_keys=False,allow_agent=False,timeout=5)
            _,st,_=client.exec_command('cat /proc/sys/kernel/random/boot_id',timeout=5)
            session['device_boot_id']=st.read().decode().strip();session['frame_clock_id']='cam2_monotonic_boot_'+session['device_boot_id']
            with client.open_sftp() as sf:
                sf.mkdir(remote);sf.put(str(script),remote+'/capture.py')
                command='timeout '+str(max(60,int(a.count*(a.interval+1)+40)))+'s python3 -u '+shlex.quote(remote+'/capture.py')
                command+=' stills --mode 1080p --count '+str(a.count)+' --interval '+str(a.interval)+' --warmup-frames '+str(a.warmup_frames)
                command+=' --lock-auto-exposure --output '+shlex.quote(remote+'/frames')+' 2>&1'
                _,stdout,_=client.exec_command(command,timeout=max(90,int(a.count*(a.interval+1)+60)))
                delivered=None;source=None
                for line in stdout:
                    log.append(line)
                    if line.startswith('{'):
                        try:meta=json.loads(line)
                        except json.JSONDecodeError:continue
                        if meta.get('delivered_size'):delivered=meta['delivered_size']
                    if not line.startswith('Saved '):continue
                    name=line.strip().split(' ',1)[1]
                    if Path(name).name!=name or not name.endswith('.nv21'):raise ValueError('Unexpected capture filename')
                    if source is None:
                        folders=sf.listdir(remote+'/frames')
                        if len(folders)!=1:raise ValueError('Expected one isolated capture')
                        source=remote+'/frames/'+folders[0];session['remote_frames']=source
                    if delivered is None:raise ValueError('Missing delivered dimensions')
                    sf.get(source+'/'+name,str(a.output/name));w,h=delivered
                    data=np.fromfile(a.output/name,np.uint8)
                    if data.size!=w*h*3//2:raise ValueError('Bad NV21 byte count')
                    gray=data[:w*h].reshape(h,w)
                    detection=detect_checkerboard(gray,a.minimum_grid,a.minimum_corners)
                    ok=detection['found'];shape=detection.get('grid');corners=np.asarray(detection['corners'],np.float32) if ok else None
                    usable=bool(ok)
                    record=dict(file=name,found=bool(ok),grid=shape,corner_count=len(corners) if ok else 0,
                        enough_corners=usable,pose_diversity_checked=False,metric_valid=False,
                        raw_sha256=hashlib.sha256(data.tobytes()).hexdigest(),corners=corners.reshape(-1,2).tolist() if ok else None,
                        detection=detection)
                    observations.append(record)
                    preview=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR)
                    if ok:cv2.drawChessboardCorners(preview,tuple(shape),corners,True)
                    cv2.imwrite(str(a.output/'overlays'/name.replace('.nv21','.jpg')),preview)
                    (a.output/'corner-diagnostics.json').write_text(json.dumps(observations,indent=2)+'\n',encoding='utf-8')
                    print(f'View {len(observations):02d}/{a.count}: grid={shape}, corners={record["corner_count"]}, enough={usable}',flush=True)
                session['remote_exit_status']=stdout.channel.recv_exit_status()
                if session['remote_exit_status'] or source is None:raise RuntimeError('Board capture failed or produced no frames')
                for entry in sf.listdir_attr(source):
                    if entry.filename.endswith(('.json','.csv')):sf.get(source+'/'+entry.filename,str(a.output/entry.filename))
    except Exception as error:
        failure=error;session['failure']=type(error).__name__+': '+str(error)
    finally:
        session['host_end_utc']=datetime.now(timezone.utc).isoformat();session['downloaded_frames']=len(observations)
        session['enough_corner_frames']=sum(r['enough_corners'] for r in observations)
        (a.output/'session.json').write_text(json.dumps(session,indent=2)+'\n',encoding='utf-8')
        (a.output/'capture.log').write_text(''.join(log),encoding='utf-8')
    if failure:raise failure
    print(json.dumps(dict(captured=len(observations),enough_corner_frames=session['enough_corner_frames'],output=str(a.output))),flush=True)


if __name__=='__main__':main()
