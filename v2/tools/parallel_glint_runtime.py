"""Baseline GC/nice lifecycle for both independent parallel App owners."""
from pathlib import Path
import json
from gc_timing_probe import GcTimingProbe
from light_schedule import NiceScope, thread_inventory
from tracking_runtime import CaptureGcWindow, prepare_collection


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


class ParallelRuntimeScope:
    def __init__(self,path,precollect=True,freeze=True,defer=False,nice=None):
        self.path=Path(path);self.precollect=precollect
        self.gc=CaptureGcWindow(defer,freeze);self.priority=NiceScope(nice)
        self.probe=GcTimingProbe(256);self.info={};self.closed=False

    def start(self):
        self.info['threads_before']=thread_inventory()
        self.info['precollect']=prepare_collection(self.precollect)
        self.priority.start()
        self.probe.start();self.gc.start()
        self.info.update(priority=dict(self.priority.info),gc_window=dict(self.gc.info),threads_during=thread_inventory())
        write_json(self.path,self.info)
        return self.info

    def close(self):
        if self.closed:return self.info
        self.info['gc_events']=self.probe.stop()
        try:
            self.info['priority']=self.priority.finish()
        finally:
            self.info['gc_window']=self.gc.finish()
            self.info['threads_after']=thread_inventory()
            self.closed=True
            write_json(self.path,self.info)
        return self.info


class ManagedCam2Yolo:
    def __init__(self,model,frontend_library,width,height,runtime_path,precollect=True,freeze=True,defer=False,nice=None):
        from cam2_async_yolo import Cam2Yolo
        self.backend=Cam2Yolo(model,frontend_library,width,height,(0,0))
        self.scope=ParallelRuntimeScope(runtime_path,precollect,freeze,defer,nice)
        try:
            runtime=self.scope.start()
            self.info=dict(self.backend.info,runtime=dict(priority=runtime['priority'],gc_window=runtime['gc_window']),role='NPU owner / CPU0')
        except BaseException:
            try:self.backend.close()
            finally:self.scope.close()
            raise

    def __call__(self,*args):return self.backend(*args)

    def close(self):
        try:self.backend.close()
        finally:self.scope.close()


def create_managed_backend(**kwargs):return ManagedCam2Yolo(**kwargs)
