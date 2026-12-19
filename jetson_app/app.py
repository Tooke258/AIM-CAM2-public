"""AIM Jetson receiver and solver dashboard. Default run is unlimited."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import signal
import threading
import time
from urllib.parse import urlsplit
import webbrowser
from bootstrap import ROOT
from service import JetsonService, read_config
from version import APP_VERSION


def make_server(engine, port, host='127.0.0.1'):
    token=secrets.token_urlsafe(24)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):pass
        def reply(self, code, data, mime='application/json; charset=utf-8'):
            if not isinstance(data, bytes):data=json.dumps(data,allow_nan=False,separators=(',',':')).encode()
            self.send_response(code); self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(data))); self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff'); self.end_headers()
            try:self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/':
                page=(ROOT/'static/index.html').read_text(encoding='utf-8').replace('__TOKEN__',token)
                self.reply(200,page.encode(),'text/html; charset=utf-8')
            elif path=='/api/status':self.reply(200,engine.snapshot())
            elif path=='/api/latest':self.reply(200,engine.snapshot()['result'])
            elif path=='/health':self.reply(200,dict(app='aim-jetson',version=APP_VERSION,state=engine.state,simulated=engine.demo))
            else:self.reply(404,dict(error='not found'))
        def do_POST(self):
            if urlsplit(self.path).path!='/api/action':return self.reply(404,dict(error='not found'))
            if self.headers.get('X-AIM-Token')!=token:return self.reply(403,dict(error='invalid local action token'))
            origin=self.headers.get('Origin')
            if origin and urlsplit(origin).netloc!=self.headers.get('Host'):return self.reply(403,dict(error='origin mismatch'))
            try:
                length=int(self.headers.get('Content-Length','0'))
                if not 0<length<=1024:raise ValueError('invalid body length')
                action=json.loads(self.rfile.read(length))['action']
                actions=dict(start=engine.start,stop=engine.stop,confirm_reference=engine.confirm_reference,
                             revoke_reference=engine.revoke_reference)
                if action not in actions:raise ValueError('unsupported action')
                actions[action]();self.reply(200,dict(ok=True,state=engine.state))
            except (ValueError,KeyError,TypeError,RuntimeError,OSError) as e:self.reply(400,dict(error=str(e)[:300]))
    server=ThreadingHTTPServer((host,port),Handler);server.daemon_threads=True
    return server


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'settings.json')
    p.add_argument('--demo',action='store_true',help='Loopback simulation, no camera or controller connection')
    p.add_argument('--verify',action='store_true',help='Frozen-file offline replay only; opens no sockets')
    p.add_argument('--no-browser',action='store_true');p.add_argument('--port',type=int)
    p.add_argument('--run-dir',type=Path);p.add_argument('--seconds',type=float,default=0.,help='0 = unlimited')
    a=p.parse_args()
    if a.verify:
        from verify_offline import verify
        print(json.dumps(verify(),indent=2));return
    if not math.isfinite(a.seconds) or a.seconds<0:p.error('invalid duration')
    cfg=read_config(a.config)
    port=cfg['http']['port'] if a.port is None else a.port
    if not 0<=port<=65535:p.error('invalid HTTP port')
    engine=JetsonService(cfg,run_dir=a.run_dir,demo=a.demo)
    server=None;thread=None;stop=threading.Event()
    def request_stop(*args):stop.set()
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    try:
        server=make_server(engine,port)
        engine.start()
        thread=threading.Thread(target=server.serve_forever,name='aim-dashboard',daemon=True);thread.start()
        url=f'http://127.0.0.1:{server.server_port}/'
        ready=dict(url=url,simulated=a.demo,version=APP_VERSION,run_dir=str(engine.run_dir))
        (engine.run_dir/'app-ready.json').write_text(json.dumps(ready,indent=2),encoding='utf-8')
        print(json.dumps(ready),flush=True)
        if not a.no_browser:webbrowser.open(url)
        stop.wait(a.seconds if a.seconds else None)
    finally:
        if server and thread:server.shutdown();thread.join(2)
        if server:server.server_close()
        engine.close()
        print(json.dumps(dict(stopped=True,motor_commands_sent=False,simulated=a.demo)),flush=True)


if __name__=='__main__':main()
