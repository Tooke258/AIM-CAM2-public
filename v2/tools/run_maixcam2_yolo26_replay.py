"""Host-side isolated CAM2 replay. Requires paramiko and a pinned SSH host key."""
import argparse
import json
import os
from pathlib import Path
import shlex


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host', default='10.6.100.1')
    p.add_argument('--host-key-alias', help='Known-host entry for this same board on another interface')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--compiled', type=Path)
    p.add_argument('--family', choices=('yolo11','yolo26'), required=True)
    p.add_argument('--head', choices=('one2one','one2many'), default='one2one')
    p.add_argument('--decoder', choices=('sdk','raw'), default='sdk')
    p.add_argument('--integer-boxes', action='store_true')
    p.add_argument('--conf', type=float, default=.20)
    p.add_argument('--tag', default='', help='Optional result suffix for threshold experiments')
    p.add_argument('--reference', default='/root/maix-steelball-replay-MqSsDCp8')
    p.add_argument('--dataset-remote', help='Alternate already-prepared remote replay directory')
    p.add_argument('--dataset-local',type=Path,help='Upload a prepared frames.json and tiles/*.png to the experiment directory')
    p.add_argument('--remote', default='/root/aim-yolo26-pilot-20261118')
    p.add_argument('--limit', type=int)
    a = p.parse_args()
    if a.family=='yolo11' and a.compiled:
        p.error('YOLO11 reference weights are read-only; omit --compiled')
    import paramiko
    password = os.environ.get('MAIXCAM2_SSH_PASSWORD')
    if password is None:
        p.error('Set MAIXCAM2_SSH_PASSWORD in the process environment')
    a.output.mkdir(parents=True,exist_ok=True)
    q = shlex.quote
    with paramiko.SSHClient() as c:
        c.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
        if a.host_key_alias:
            keys = c.get_host_keys().lookup(a.host_key_alias)
            if not keys:
                p.error('The host-key alias has no pinned key')
            for kind, key in keys.items():
                c.get_host_keys().add(a.host, kind, key)
        c.connect(a.host,username='root',password=password,look_for_keys=False,allow_agent=False,
                  timeout=5,auth_timeout=5)

        def run(command, log=None):
            _, stdout, _ = c.exec_command(command+' 2>&1',timeout=240)
            data = stdout.read()
            if log:
                log.write_bytes(data)
            print(data.decode(errors='replace')[-2500:],flush=True)
            if stdout.channel.recv_exit_status():
                raise RuntimeError('Board command failed; see replay log')

        run('mkdir -p '+q(a.remote))
        tag=a.family if a.family=='yolo11' else a.family+'-'+a.head
        model = a.remote+'/'+tag+'.mud'
        if a.family=='yolo26' and not a.compiled:
            p.error('--compiled is required for YOLO26')
        weight = (a.remote+'/'+tag+'.axmodel' if a.family=='yolo26'
                  else a.reference+'/baseline/steel_ball_vnpu.axmodel')
        mud = ('[basic]\ntype = axmodel\nmodel_npu = '+weight+'\nmodel_vnpu = '+weight+
               '\n\n[extra]\nmodel_type = '+a.family+'\ntype = detector\ninput_type = rgb\n'
               'labels = steel_ball\ninput_cache = true\noutput_cache = true\n'
               'input_cache_flush = true\noutput_cache_inval = true\nmean = 0,0,0\n'
               'scale = 0.00392156862745098,0.00392156862745098,0.00392156862745098\n')
        with c.open_sftp() as sf:
            sf.put(str(Path(__file__).with_name('replay_maixcam2_detector.py')),a.remote+'/replay.py')
            sf.put(str(Path(__file__).with_name('maixcam2_yolo_raw.py')),a.remote+'/maixcam2_yolo_raw.py')
            if a.compiled:
                sf.put(str(a.compiled/'steel_ball_vnpu.axmodel'),weight)
            with sf.open(model,'w') as f:
                f.write(mud)
            if a.dataset_local:
                dataset=a.remote+'/replay-input'
                for path in (dataset,dataset+'/tiles'):
                    try:
                        sf.stat(path)
                    except FileNotFoundError:
                        sf.mkdir(path)
                sf.put(str(a.dataset_local/'frames.json'),dataset+'/frames.json')
                for file in sorted((a.dataset_local/'tiles').glob('*.png')):
                    sf.put(str(file),dataset+'/tiles/'+file.name)
            else:
                dataset=a.dataset_remote or a.reference+'/replay-input'
        suffix=('-'+a.decoder)+('-integer' if a.integer_boxes else '')+('-'+a.tag if a.tag else '')
        output = a.remote+'/'+tag+suffix+('-smoke' if a.limit else '')+'.json'
        command = ('python3 -u '+q(a.remote+'/replay.py')+' --family '+a.family+
                   ' --model '+q(model)+' --dataset '+q(dataset)+
                   ' --output '+q(output)+' --decoder '+a.decoder+' --conf '+str(a.conf))
        if a.integer_boxes:
            command += ' --integer-boxes'
        if a.limit:
            command += ' --limit '+str(a.limit)
        if (a.family=='yolo26' and a.head=='one2many') or (a.family=='yolo11' and a.decoder=='raw'):
            command += ' --apply-nms'
        local = a.output/Path(output).name
        run(command,local.with_suffix('.log'))
        with c.open_sftp() as sf:
            sf.get(output,str(local))
        result=json.loads(local.read_text())
        print('Saved',local,'frames',len(result['frames']),flush=True)


if __name__=='__main__':
    main()
