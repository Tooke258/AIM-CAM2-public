"""Cached schedstat reads and reversible ordinary Linux nice scopes."""
import os
from pathlib import Path
import threading
import time


class LightThreadProbe:
    def __init__(self):
        self.fd=os.open('/proc/thread-self/schedstat',os.O_RDONLY)
    def read(self):return tuple(map(int,os.pread(self.fd,128,0).split()[:3]))
    def begin(self,wall_ns):
        self.wall=wall_ns;self.cpu=time.thread_time_ns();self.before=self.read()
    def finish(self,wall_ns):
        cpu=time.thread_time_ns()-self.cpu;after=self.read();wall=wall_ns-self.wall
        return dict(wall_ms=wall/1e6,thread_cpu_ms=cpu/1e6,wall_minus_thread_cpu_ms=(wall-cpu)/1e6,
                    sched_runtime_ns=after[0]-self.before[0],sched_runqueue_ns=after[1]-self.before[1],sched_slices=after[2]-self.before[2])
    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None


class LightStageProbe(LightThreadProbe):
    """Current frame only; CPU stamps at existing producer wall boundaries.

    Wall and CPU clocks are adjacent, not atomic. Signed wall-minus-CPU values
    are retained; that difference is not a measurement of scheduler wait.
    Only begin/finish read schedstat. No per-stage proc reads or history.
    """
    def begin(self,wall_ns):
        super().begin(wall_ns)
        self.points=[('read_return',wall_ns,self.cpu)]
    def mark(self,name,wall_ns):
        self.points.append((name,wall_ns,time.thread_time_ns()))
    def finish(self,wall_ns):
        self.mark('head_copy',wall_ns)
        result=super().finish(wall_ns)
        result['stages']={}
        for left,right in zip(self.points,self.points[1:]):
            wall=(right[1]-left[1])/1e6;cpu=(right[2]-left[2])/1e6
            result['stages'][right[0]]=dict(wall_ms=wall,thread_cpu_ms=cpu,wall_minus_thread_cpu_ms=wall-cpu)
        self.points.clear()
        return result


def thread_inventory(proc=Path('/proc'),pid=None,backend=os):
    """One boundary snapshot, never called per frame; no thread is modified."""
    pid=backend.getpid() if pid is None else pid
    rows=[];vanished=[]
    python_names={t.native_id:t.name for t in threading.enumerate() if t.native_id is not None}
    for path in sorted((proc/str(pid)/'task').iterdir()):
        tid=int(path.name)
        try:
            fields=(path/'stat').read_text().rsplit(')',1)[1].split()
            rows.append(dict(tid=tid,comm=(path/'comm').read_text().strip(),python_name=python_names.get(tid),start_ticks=int(fields[19]),
                nice=backend.getpriority(backend.PRIO_PROCESS,tid),policy=backend.sched_getscheduler(tid),
                rt_priority=backend.sched_getparam(tid).sched_priority,affinity=sorted(backend.sched_getaffinity(tid)),
                schedstat=list(map(int,(path/'schedstat').read_text().split()))))
        except (FileNotFoundError,ProcessLookupError):vanished.append(tid)
    return dict(pid=pid,ns=time.monotonic_ns(),threads=rows,vanished=vanished)


class NiceScope:
    def __init__(self,requested=None,backend=os):
        self.requested=requested;self.os=backend;self.info=None
    def start(self):
        before=self.os.getpriority(self.os.PRIO_PROCESS,0)
        self.info=dict(before=before,requested=self.requested,policy=self.os.sched_getscheduler(0),restored=False)
        if self.requested is not None:self.os.setpriority(self.os.PRIO_PROCESS,0,self.requested)
        self.info['during']=self.os.getpriority(self.os.PRIO_PROCESS,0)
        if self.requested is not None and self.info['during']!=self.requested:raise RuntimeError('Nice readback mismatch')
        return self.info
    def finish(self):
        if self.info is None or self.info['restored']:return self.info
        if self.os.getpriority(self.os.PRIO_PROCESS,0)!=self.info['before']:
            self.os.setpriority(self.os.PRIO_PROCESS,0,self.info['before'])
        self.info['after']=self.os.getpriority(self.os.PRIO_PROCESS,0)
        self.info['restored']=self.info['after']==self.info['before']
        if not self.info['restored']:raise RuntimeError('Nice restoration failed')
        return self.info


class DesktopNiceScope:
    """Only the exact launcher UI executable; leave its supervisor/services alone."""
    def __init__(self,requested=10,proc_root=Path('/proc')):self.requested=requested;self.saved={};self.info=None;self.proc=proc_root
    def identity(self,tid):
        return (self.proc/str(tid)/'stat').read_text().rsplit(')',1)[1].split()[19]
    def start(self):
        matches=[]
        for p in self.proc.iterdir():
            if not p.name.isdigit():continue
            try:args=(p/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')
            except OSError:continue
            if args==[b'/maixapp/apps/launcher/launcher',b'daemon']:matches.append(int(p.name))
        if len(matches)!=1:raise RuntimeError(('Expected one desktop UI',matches))
        self.pid=matches[0];self.pid_identity=self.identity(self.pid)
        tids=[int(p.name) for p in (self.proc/str(self.pid)/'task').iterdir()]
        self.saved={tid:(self.identity(tid),os.getpriority(os.PRIO_PROCESS,tid)) for tid in tids}
        values={v[1] for v in self.saved.values()}
        if len(values)!=1:raise RuntimeError('Desktop threads have mixed original nice values')
        self.original=values.pop()
        self.info=dict(pid=self.pid,before=self.original,requested=self.requested,threads=tids,restored=False)
        try:
            for tid in tids:os.setpriority(os.PRIO_PROCESS,tid,self.requested)
            self.info['during']={str(tid):os.getpriority(os.PRIO_PROCESS,tid) for tid in tids}
            if any(v!=self.requested for v in self.info['during'].values()):raise RuntimeError('Desktop nice readback mismatch')
        except BaseException:
            self.finish();raise
        return self.info
    def finish(self):
        if self.info is None or self.info['restored']:return self.info
        restored={}
        try:
            if self.identity(self.pid)==self.pid_identity:
                for p in (self.proc/str(self.pid)/'task').iterdir():
                    tid=int(p.name)
                    try:
                        ident=self.identity(tid)
                        if tid in self.saved and ident!=self.saved[tid][0]:continue
                        target=self.saved[tid][1] if tid in self.saved else self.original
                        os.setpriority(os.PRIO_PROCESS,tid,target)
                        restored[str(tid)]=os.getpriority(os.PRIO_PROCESS,tid)==target
                    except ProcessLookupError:pass
        except FileNotFoundError:pass
        self.info.update(restored_threads=restored,restored=all(restored.values()))
        if not self.info['restored']:raise RuntimeError('Desktop nice restoration failed')
        return self.info
