"""Read-only download of new/changed photo files relative to a pre-capture index."""
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shlex


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='10.6.100.1');p.add_argument('--before-index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():p.error('Output must not already exist')
    password=os.environ.get('MAIXCAM2_SSH_PASSWORD')
    if not password:p.error('Set MAIXCAM2_SSH_PASSWORD')
    import paramiko
    before=json.loads(a.before_index.read_text(encoding='utf-8'));root=PurePosixPath(before['remote_picture_root'])
    if root!=PurePosixPath('/maixapp/share/picture'):p.error('Expected CAM2 picture root')
    old={r['path']:(r['bytes'],r['mtime_ns']) for r in before['images']}
    script="""from pathlib import Path
import json
rows=[]
for p in Path('/maixapp/share/picture').rglob('*'):
 if not p.is_symlink() and p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png']:
  s=p.stat();rows.append(dict(path=str(p),bytes=s.st_size,mtime_ns=s.st_mtime_ns))
print(json.dumps(rows))
"""
    with paramiko.SSHClient() as client:
        client.load_host_keys(str(Path.home()/'.ssh/known_hosts'))
        client.connect(a.host,username='root',password=password,look_for_keys=False,allow_agent=False,timeout=5)
        _,st,_=client.exec_command('python3 -c '+shlex.quote(script),timeout=15)
        current=json.loads(st.read().decode());changed=sorted((r for r in current if '.thumbnail' not in PurePosixPath(r['path']).parts and old.get(r['path'])!=(r['bytes'],r['mtime_ns'])),key=lambda r:(r['mtime_ns'],r['path']))
        if not changed:raise RuntimeError('No new or changed manual photo files; nothing downloaded')
        a.output.mkdir(parents=True,exist_ok=False);records=[]
        with client.open_sftp() as sf:
            for index,row in enumerate(changed):
                remote=PurePosixPath(row['path']);relative=remote.relative_to(root)
                if '..' in relative.parts or remote.suffix.lower() not in ('.jpg','.jpeg','.png'):raise ValueError('Unexpected remote image path')
                name=f'manual_{index:04d}'+remote.suffix.lower();sf.get(str(remote),str(a.output/name))
                stat=sf.stat(str(remote))
                if stat.st_size!=row['bytes'] or int(stat.st_mtime)!=row['mtime_ns']//1000000000:raise RuntimeError('Photo changed during download')
                records.append(row|dict(local_file=name,sha256=hashlib.sha256((a.output/name).read_bytes()).hexdigest()))
        (a.output/'download-manifest.json').write_text(json.dumps(dict(before_index_sha256=hashlib.sha256(a.before_index.read_bytes()).hexdigest(),photos=records,remote_files_unchanged=True),indent=2)+'\n',encoding='utf-8')
        print(json.dumps(dict(downloaded=len(records),output=str(a.output))),flush=True)


if __name__=='__main__':main()
