"""Bounded asynchronous benchmark logging; filesystem work never runs in ACK loop."""
import json,queue,threading
from pathlib import Path

class AsyncTrace:
    def __init__(self,folder):
        self.folder=Path(folder);self.queue=queue.Queue(maxsize=16384)
        self.error=None;self.closed=False;self.offered=0;self.written=0;self.peak=0
        self.ready=threading.Event();self.thread=threading.Thread(target=self._run,daemon=True,name='usb-clock-trace');self.thread.start()
        if not self.ready.wait(5):raise TimeoutError('Trace writer startup')
        if self.error:raise RuntimeError(self.error)
    def _offer(self,kind,value):
        if self.closed or self.error:raise RuntimeError(self.error or 'Trace closed')
        self.queue.put_nowait((kind,value));self.peak=max(self.peak,self.queue.qsize())
        if kind=='event':self.offered+=1
    def write(self,value):self._offer('event',value)
    def report(self,value):self._offer('progress',value)
    def _run(self):
        try:
            with (self.folder/'received.jsonl').open('x',encoding='utf-8',buffering=262144) as log:
                self.ready.set()
                while True:
                    item=self.queue.get()
                    if item is None:break
                    kind,value=item
                    if kind=='event':log.write(json.dumps(value,separators=(',',':'),allow_nan=False)+'\n');self.written+=1
                    else:(self.folder/'receiver-progress.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
        except BaseException as error:self.error=repr(error)
        finally:self.ready.set()
    def close(self):
        if self.closed:return
        self.closed=True;self.queue.put(None,timeout=2);self.thread.join(10)
        if self.thread.is_alive():raise TimeoutError('Trace writer shutdown')
        result=dict(offered=self.offered,written=self.written,peak_queue_items=self.peak,error=self.error,complete=self.offered==self.written and not self.error)
        (self.folder/'trace-summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
        if not result['complete']:raise RuntimeError('Incomplete timestamp trace: '+str(result))
