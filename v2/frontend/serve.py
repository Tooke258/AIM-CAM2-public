"""Loopback-only PC video analysis and replay service."""
import argparse
from collections import deque
import csv
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
from uuid import uuid4

HERE = Path(__file__).resolve().parent
MAX_UPLOAD = 128 * 1024 * 1024
MAX_FRAMES = 1800
STATIC = {'/': 'index.html', '/index.html': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css'}
VIDEO_EXT = {'.mp4', '.mkv', '.avi', '.mov', '.webm', '.m4v'}


def run(command, env, timeout):
    p = subprocess.run([str(x) for x in command], env=env, timeout=timeout, capture_output=True,
                       text=True, encoding='utf-8', errors='replace')
    if p.returncode:
        raise ValueError((p.stderr.strip() or p.stdout.strip() or f'进程退出码 {p.returncode}')[-1000:])
    return p.stdout


def analyze(fields, job, args, env):
    video = fields.get('video')
    if not video or not video[1]:
        raise ValueError('请选择视频')
    suffix = Path(video[0] or '').suffix.lower()
    if suffix not in VIDEO_EXT:
        raise ValueError('视频格式应为 MP4、MKV、AVI、MOV、M4V 或 WebM')
    source = job / ('input' + suffix)
    source.write_bytes(video[1])
    mode = fields.get('mode', (None, b'pixel'))[1].decode('ascii')
    common = ['--input', source, '--output', job]
    if mode == 'pixel':
        exe = args.bin_dir / ('ball_tracker_v2' + ('.exe' if os.name == 'nt' else ''))
        command = [exe, *common, '--radius-dynamics', 'adaptive', '--max-frames', str(MAX_FRAMES)]
        raw_seed = [fields.get(k, (None, b''))[1].decode('ascii').strip() for k in ('x','y','radius')]
        if any(raw_seed):
            if not all(raw_seed):
                raise ValueError('初始球心 X、Y 和半径需要同时填写')
            x,y,r = map(float,raw_seed)
            if not all(math.isfinite(v) and 0 <= v <= 100000 for v in (x,y,r)) or r < 4:
                raise ValueError('初始球心或半径无效，半径至少 4 像素')
            command += ['--seed', str(x), str(y), str(r)]
        preview_input = job/'annotated.avi'
    elif mode == 'rail':
        exe = args.bin_dir / ('ball_tracker_glint' + ('.exe' if os.name == 'nt' else ''))
        command = [exe, *common, '--limit', str(MAX_FRAMES), '--rail-recovery', '--outline-standalone',
                   '--glint-color', 'green']
        for key in ('rig','track-rig','encoder','timestamps','timing-profile','encoder-index'):
            data = fields.get(key, (None,b''))[1]
            if not data:
                if key == 'encoder-index':
                    continue
                raise ValueError(f'滑槽模式缺少 {key} 文件')
            path = job / (key + ('.json' if key in ('rig','track-rig','timing-profile') else '.csv'))
            path.write_bytes(data)
            command += ['--'+key,path]
        preview_input = source
    else:
        raise ValueError('未知分析模式')
    if not exe.is_file():
        raise ValueError(f'缺少分析程序 {exe.name}，请先构建 V2 Release')
    run(command, env, 240)
    summary = json.loads((job/'summary.json').read_text(encoding='utf-8'))
    n = summary['frames']
    if not isinstance(n,int) or not 0 < n <= MAX_FRAMES:
        raise ValueError('没有得到可回放的分析结果')
    fps = summary.get('fps') if mode == 'pixel' else summary.get('timebase',{}).get('nominal_fps')
    if not isinstance(fps,(float,int)) or not 1 <= fps <= 240:
        raise ValueError('无法确定预览帧率')
    # Build a browser-compatible frame-for-frame proxy. Its synthetic CFR
    # timeline is separate from the source measurement timestamps.
    rate = max(1, round(fps))
    progress = run([args.ffmpeg, '-hide_banner','-loglevel','error','-nostdin','-y',
        '-i',preview_input,'-map','0:v:0','-an','-sn','-dn','-frames:v',str(n),
        '-vf',f'settb=AVTB,setpts=N/({rate}*TB),pad=ceil(iw/2)*2:ceil(ih/2)*2',
        '-fps_mode','passthrough','-enc_time_base',f'1:{rate}','-c:v','libx264','-preset','veryfast',
        '-pix_fmt','yuv420p','-movflags','+faststart','-progress','pipe:1',job/'preview.mp4'], env,180)
    done = re.findall(r'^frame=(\d+)\s*$',progress,re.M)
    if not done or int(done[-1]) != n:
        raise ValueError('预览视频与结果帧数不一致，停止展示以免帧错配')
    track = job / ('track.csv' if mode=='pixel' else 'rail_state.csv')
    with track.open(encoding='utf-8', newline='') as f:
        indices=[int(r['frame']) for r in csv.DictReader(f)]
    if indices != list(range(n)):
        raise ValueError('结果 CSV 帧编号不连续')
    payload = dict(mode=mode,name=Path(video[0]).name,summary=summary,frames=n,preview_fps=rate,
                   trace=track.read_text(encoding='utf-8'),
                   glints=(job/'glints.csv').read_text(encoding='utf-8') if mode=='rail' else None,
                   preview=f'/runs/{job.name}/preview.mp4',limit=MAX_FRAMES)
    for file in (source, job/'annotated.avi'):
        file.unlink(missing_ok=True)
    return payload


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, args, root, env):
        self.args, self.root, self.env = args, root, env
        self.busy, self.completed = threading.Lock(), deque()
        super().__init__(('127.0.0.1',args.port), Handler)


class Handler(BaseHTTPRequestHandler):
    def json(self, status, data):
        payload = json.dumps(data,ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(payload)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def host_ok(self):
        return self.headers.get('Host') in {f'{h}:{self.server.server_port}' for h in ('localhost','127.0.0.1')}

    def do_GET(self):
        if not self.host_ok():
            self.json(403,{'error':'请通过本机回环地址访问'})
            return
        if self.path == '/api/status':
            self.json(200,{'available':True,'max_bytes':MAX_UPLOAD,'max_frames':MAX_FRAMES})
            return
        if self.path in STATIC:
            path = HERE / STATIC[self.path]
        else:
            m = re.fullmatch(r'/runs/([0-9a-f]{32})/preview\.mp4',self.path)
            if not m:
                self.json(404,{'error':'未找到资源'})
                return
            path = self.server.root / m.group(1) / 'preview.mp4'
        try:
            f=path.open('rb')
        except FileNotFoundError:
            self.json(404,{'error':'未找到资源'})
            return
        with f:
            size=os.fstat(f.fileno()).st_size
            start,end,status=0,size-1,200
            if self.headers.get('Range') and path.suffix=='.mp4':
                m=re.fullmatch(r'bytes=(\d*)-(\d*)',self.headers['Range'])
                if not m or not any(m.groups()):
                    self.send_error(416)
                    return
                a,b=m.groups()
                if a:
                    start,end=int(a),min(int(b),size-1) if b else size-1
                else:
                    start=max(0,size-int(b))
                if not 0<=start<=end<size:
                    self.send_error(416)
                    return
                status=206
            self.send_response(status)
            content_type=mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
            self.send_header('Content-Type',content_type+('; charset=utf-8' if path.suffix in ('.html','.js','.css') else ''))
            self.send_header('Content-Length',str(end-start+1))
            self.send_header('Cache-Control','no-store')
            if path.suffix=='.mp4':
                self.send_header('Accept-Ranges','bytes')
            if status==206:
                self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
            self.end_headers()
            try:
                f.seek(start)
                remaining=end-start+1
                while remaining:
                    data=f.read(min(remaining,128*1024))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining-=len(data)
            except (BrokenPipeError,ConnectionResetError):
                pass

    def do_POST(self):
        if self.path!='/api/analyze' or not self.host_ok() or self.headers.get('Origin')!='http://'+self.headers['Host']:
            self.json(403,{'error':'仅接受本机同源页面的分析请求'})
            return
        try:
            n=int(self.headers.get('Content-Length',''))
        except ValueError:
            self.json(411,{'error':'请求缺少文件长度'})
            return
        content=self.headers.get('Content-Type','')
        if not 0<n<=MAX_UPLOAD:
            self.json(413,{'error':'文件总大小上限为 128 MiB'})
            return
        if not content.startswith('multipart/form-data;'):
            self.json(415,{'error':'请使用页面的本地分析表单'})
            return
        if not self.server.busy.acquire(blocking=False):
            self.json(409,{'error':'已有视频正在分析，请稍后重试'})
            return
        job=self.server.root / uuid4().hex
        job.mkdir()
        try:
            self.connection.settimeout(40)
            request=BytesParser(policy=policy.default).parsebytes(
                ('Content-Type: '+content+'\r\n\r\n').encode('ascii')+self.rfile.read(n))
            if not request.is_multipart() or request.defects:
                raise ValueError('文件上传不完整')
            fields={}
            for part in request.iter_parts():
                key=part.get_param('name',header='content-disposition')
                if key is None or key in fields:
                    raise ValueError('分析表单字段无效或重复')
                fields[key]=(part.get_filename(),part.get_payload(decode=True))
            payload=analyze(fields,job,self.server.args,self.server.env)
            self.server.completed.append(job)
            while len(self.server.completed)>4:
                shutil.rmtree(self.server.completed.popleft(),ignore_errors=True)
            self.json(200,payload)
        except (ValueError, OSError, subprocess.TimeoutExpired, KeyError) as e:
            shutil.rmtree(job,ignore_errors=True)
            error='分析或预览生成超时' if isinstance(e,subprocess.TimeoutExpired) else str(e)
            self.json(400,{'error':error})
        finally:
            self.server.busy.release()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port',type=int,default=8766)
    p.add_argument('--bin-dir',type=Path,default=HERE.parent/'build'/'Release')
    p.add_argument('--opencv-bin',type=Path,default=Path('E:/opencv-cuda-4.13.0/x64/vc17/bin') if os.name=='nt' else None)
    p.add_argument('--ffmpeg')
    args=p.parse_args()
    if not args.ffmpeg:
        args.ffmpeg=shutil.which('ffmpeg')
        if not args.ffmpeg:
            try:
                import imageio_ffmpeg
                args.ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
            except (ImportError,RuntimeError):
                p.error('请提供 --ffmpeg 或安装 imageio-ffmpeg')
    env=os.environ.copy()
    if args.opencv_bin:
        env['PATH']=str(args.opencv_bin.resolve())+os.pathsep+env.get('PATH','')
    args.bin_dir=args.bin_dir.resolve()
    with tempfile.TemporaryDirectory(prefix='aim-local-') as root, Server(args,Path(root),env) as server:
        print(f'http://127.0.0.1:{server.server_port}/',flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__=='__main__':
    main()
