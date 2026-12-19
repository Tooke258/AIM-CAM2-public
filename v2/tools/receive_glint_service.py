"""Long-running AIMO receiver with bounded compute/log owners. No motor commands."""
import argparse
import json
import math
from pathlib import Path
import socket
import signal
import threading
import time

from receive_glint_results import receive
from result_receiver_runtime import LatestResultRuntime,RotatingEventLog


class ReceiverConnection:
    def __init__(self,runtime,host,port,*,seconds=0.,reconnect=True,sync_interval_s=.2):
        self.runtime=runtime;self.host=host;self.port=port;self.seconds=seconds
        self.reconnect=reconnect;self.sync_interval_s=sync_interval_s
        self.stop=threading.Event();self.lock=threading.Lock();self.sock=None;self.error=None
        self.thread=threading.Thread(target=self._run,name='aim-result-receive',daemon=True);self.thread.start()

    def _run(self):
        begin=time.monotonic()
        try:
            while not self.stop.is_set():
                remaining=max(0.,self.seconds-(time.monotonic()-begin)) if self.seconds else 0.
                if self.seconds and remaining<=0:break
                try:
                    with socket.create_connection((self.host,self.port),timeout=min(1.,remaining) if self.seconds else 1.) as sock:
                        with self.lock:self.sock=sock
                        if self.stop.is_set():break
                        receive(sock,remaining,self.runtime.submit,lambda _:None,
                            sync_interval_s=self.sync_interval_s,clock_max_age_s=3.,stop_event=self.stop)
                    self.error=None
                except (OSError,EOFError,ValueError,TimeoutError) as error:
                    self.error=None if self.stop.is_set() else f'{type(error).__name__}: {error}'[:240]
                finally:
                    with self.lock:self.sock=None
                    self.runtime.disconnect(self.error)
                if not self.reconnect:break
                self.stop.wait(.5)
        except Exception as error:
            self.error=f'{type(error).__name__}: {error}'[:240];self.runtime.disconnect(self.error)

    def close(self):
        self.stop.set()
        with self.lock:
            if self.sock is not None:
                try:self.sock.shutdown(socket.SHUT_RDWR)
                except OSError:pass
        self.thread.join(2.)
        if self.thread.is_alive():raise TimeoutError('Receiver socket owner failed to stop')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='10.6.100.1');p.add_argument('--port',type=int,default=18766)
    p.add_argument('--seconds',type=float,default=0.,help='0 runs until stopped; global connection/retry budget otherwise')
    p.add_argument('--once',action='store_true',help='Exit after one connection instead of reconnecting')
    p.add_argument('--run-dir',type=Path,required=True,help='New directory; never overwrites a previous run')
    p.add_argument('--max-age-ms',type=float,default=100.)
    p.add_argument('--compute-mode',choices=('inline','worker'),default='inline',help='Inline after ACK for light geometry; worker for isolated heavy processing')
    p.add_argument('--log-queue',type=int,default=256);p.add_argument('--log-mib',type=int,default=8)
    p.add_argument('--log-files',type=int,default=8)
    p.add_argument('--no-event-log',action='store_true',help='Disable per-frame JSON recording; status/final summaries remain')
    p.add_argument('--bearing-config',type=Path);p.add_argument('--pitch-reference',type=Path)
    p.add_argument('--geometry-config',type=Path);p.add_argument('--controller-jsonl',type=Path)
    p.add_argument('--controller-stopwatch-frequency',type=int)
    p.add_argument('--reference-epoch-confirmed',action='store_true',help='Explicit continuity assertion for an existing horizontal reference')
    a=p.parse_args()
    if not math.isfinite(a.seconds) or a.seconds<0 or not 1024<=a.port<=65535:p.error('Invalid time/port')
    if not math.isfinite(a.max_age_ms) or a.max_age_ms<=0:p.error('Invalid freshness limit')
    if not 1<=a.log_queue<=4096 or not 1<=a.log_mib<=1024 or not 1<=a.log_files<=128:p.error('Invalid log bounds')
    rig=(a.bearing_config,a.pitch_reference,a.geometry_config,a.controller_jsonl)
    if any(rig) and not all(rig):p.error('Rig calculation requires all four configuration/controller paths')
    a.run_dir.mkdir(parents=True,exist_ok=False)
    runtime=connection=controller=log=None;status_errors=0;interrupted=False
    def terminate(signum,frame):raise KeyboardInterrupt
    old_sigterm=signal.signal(signal.SIGTERM,terminate)
    try:
        processor=None
        if all(rig):
            from rig_result_processor import ControllerSnapshotTail,RigResultProcessor
            controller=ControllerSnapshotTail(a.controller_jsonl,stopwatch_frequency=a.controller_stopwatch_frequency)
            processor=RigResultProcessor(*rig[:3],controller,reference_epoch_confirmed=a.reference_epoch_confirmed)
        if not a.no_event_log:
            log=RotatingEventLog(a.run_dir/'logs',capacity=a.log_queue,max_bytes=a.log_mib*1024*1024,max_files=a.log_files)
        runtime=LatestResultRuntime(processor=processor,event_log=log,max_age_ms=a.max_age_ms,compute_mode=a.compute_mode)
        connection=ReceiverConnection(runtime,a.host,a.port,seconds=a.seconds,reconnect=not a.once)
        while connection.thread.is_alive():
            snapshot=runtime.snapshot();snapshot['generated_pc_ns']=time.monotonic_ns()
            temporary=a.run_dir/'status.tmp'
            snapshot['status_write_errors']=status_errors
            try:
                temporary.write_text(json.dumps(snapshot,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
                temporary.replace(a.run_dir/'status.json')
            except OSError:status_errors+=1
            connection.thread.join(.5)
    except KeyboardInterrupt:interrupted=True
    finally:
        try:
            if connection:connection.close()
        finally:
            try:
                if runtime:
                    result=runtime.close()
                    result.update(generated_pc_ns=time.monotonic_ns(),status_write_errors=status_errors)
                    (a.run_dir/'final.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n',encoding='utf-8')
                    try:
                        temporary=a.run_dir/'status.tmp'
                        temporary.write_text(json.dumps(result,allow_nan=False)+'\n',encoding='utf-8')
                        temporary.replace(a.run_dir/'status.json')
                    except OSError:pass
                    print(json.dumps(result,allow_nan=False),flush=True)
                elif log:log.close()
            finally:
                if controller:controller.close()
                signal.signal(signal.SIGTERM,old_sigterm)
    if not interrupted and connection and connection.error:raise SystemExit(1)


if __name__=='__main__':main()
