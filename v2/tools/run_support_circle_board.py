"""Host: run the same NV21-luma refinement benchmark on an existing board capture."""
import argparse
import json
import os
from pathlib import Path
import shlex


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True)
    p.add_argument('--coarse-remote')
    p.add_argument('--negative',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--host',default='10.6.100.1')
    p.add_argument('--native',action='store_true',help='Build and use isolated native C++ refiner')
    p.add_argument('--tracking',action='store_true')
    p.add_argument('--targets',type=Path,help='Paired/multiple-target configuration; separate states per tray')
    p.add_argument('--setting',default='full320')
    p.add_argument('--manual-seeds',action='store_true',help='Diagnostic only; requires --targets')
    p.add_argument('--verify-candidates',action='store_true',help='Multiple-target benchmark: geometrically verify candidates')
    a=p.parse_args()
    if (a.targets and a.negative) or ((a.manual_seeds or a.verify_candidates) and not a.targets):
        p.error('Use --targets without --negative; manual seeds require targets')
    import paramiko
    password=os.environ.get('MAIXCAM2_SSH_PASSWORD')
    if not password or (not a.negative and not a.coarse_remote):
        p.error('Need SSH password and either coarse results or --negative')
    meta=json.loads((a.capture/'session.json').read_text())
    remote=meta['remote_root']+'/support-refinement'
    q=shlex.quote
    with paramiko.SSHClient() as c:
        c.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
        c.connect(a.host,username='root',password=password,look_for_keys=False,allow_agent=False,timeout=5)
        with c.open_sftp() as sf:
            try:
                sf.stat(remote)
            except FileNotFoundError:
                sf.mkdir(remote)
            names=['refine_support_circle.py','benchmark_support_circle.py']
            if a.targets:
                names+=['benchmark_support_targets.py']
            if a.native:
                names+=['support_circle_native.py','support_circle_native.cpp']
            for name in names:
                sf.put(str(Path(__file__).with_name(name)),remote+'/'+name)
            if a.targets:
                sf.put(str(a.targets),remote+'/targets.json')
        if a.native:
            build=('g++ -O3 -std=c++17 -shared -fPIC -ffp-contract=off -I/usr/include/opencv4 '+
                   q(remote+'/support_circle_native.cpp')+' -L/usr/lib -lopencv_imgproc -lopencv_core -o '+
                   q(remote+'/libaim_support_circle.so')+' 2>&1')
            _,stdout,_=c.exec_command(build,timeout=180)
            log=stdout.read()
            a.output.with_suffix('.build.log').write_bytes(log)
            if stdout.channel.recv_exit_status():
                raise RuntimeError('Native build failed; see build log')
        script='benchmark_support_targets.py' if a.targets else 'benchmark_support_circle.py'
        command=('python3 -u '+q(remote+'/'+script)+' --capture '+q(meta['remote_frames'])+
                 ' --output '+q(remote+'/result.json'))
        command+=' --negative' if a.negative else ' --coarse '+q(a.coarse_remote)
        if a.native:
            command+=' --library '+q(remote+'/libaim_support_circle.so')
        if a.tracking:
            command+=' --tracking'
        if a.targets:
            command+=' --targets '+q(remote+'/targets.json')+' --setting '+q(a.setting)
        if a.manual_seeds:
            command+=' --manual-seeds'
        if a.verify_candidates:
            command+=' --verify-candidates'
        _,stdout,_=c.exec_command(command+' 2>&1',timeout=180)
        log=stdout.read()
        a.output.with_suffix('.log').write_bytes(log)
        print(log.decode(errors='replace')[-2000:],flush=True)
        if stdout.channel.recv_exit_status():
            raise RuntimeError('Board refinement replay failed')
        with c.open_sftp() as sf:
            sf.get(remote+'/result.json',str(a.output))


if __name__=='__main__':
    main()
