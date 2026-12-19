"""Trace-only compaction and measured startup collection; no detector changes."""
import gc
from collections import deque
import os
from pathlib import Path
import time


def compact_observation(row):
    # Keep every scalar/state/coordinate and selected coarse box for the replay.
    # These two verbose object graphs are used only for detailed candidate audits.
    row.pop('candidates',None)
    row.pop('glint',None)
    return row


def prepare_collection(enabled):
    before=gc.isenabled()
    begin=time.monotonic_ns()
    collected=gc.collect() if enabled else None
    if gc.isenabled()!=before:raise RuntimeError('Startup collection changed GC state')
    return dict(requested=enabled,collected=collected,ms=(time.monotonic_ns()-begin)/1e6,
                automatic_gc_enabled=before,thresholds=list(gc.get_threshold()))


class CaptureGcWindow:
    """Defer automatic cycle scans only inside one finite acquisition window."""
    def __init__(self,defer=False,freeze=False):
        if defer and freeze:raise ValueError('Select deferred or frozen startup GC')
        self.defer=defer;self.freeze=freeze;self.active=False;self.info=None
    def start(self):
        if self.info is not None:raise RuntimeError('GC window cannot be reused')
        self.info=dict(requested=self.defer,original_enabled=gc.isenabled(),thresholds=list(gc.get_threshold()))
        if self.freeze:
            if gc.get_freeze_count():raise RuntimeError('Existing frozen generation cannot be modified')
            gc.freeze()
            self.info.update(frozen_startup=True,frozen_objects=gc.get_freeze_count())
        if self.defer:gc.disable()
        self.active=True
        self.info['capture_enabled']=gc.isenabled()
        return self.info
    def finish(self,collect=True):
        if not self.active:return self.info
        if gc.isenabled()!=self.info['original_enabled']:
            gc.enable() if self.info['original_enabled'] else gc.disable()
        if self.freeze:
            gc.unfreeze()
            self.info['restored_freeze_count']=gc.get_freeze_count()
        self.active=False
        self.info['restored_enabled']=gc.isenabled()
        self.info['post_capture_collection']=prepare_collection(True) if (self.defer or self.freeze) and collect else None
        if gc.isenabled()!=self.info['original_enabled'] or list(gc.get_threshold())!=self.info['thresholds']:
            raise RuntimeError('GC window did not restore original collector state')
        return self.info


def rss_bytes():
    try:
        return int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    except (FileNotFoundError,AttributeError,OSError):
        return None


class RuntimeMemory:
    def __init__(self,interval_ns=1000000000,max_samples=None):
        self.interval_ns=interval_ns;self.next_ns=0;self.samples=[] if max_samples is None else deque(maxlen=max_samples)
        self.total_samples=0;self.peak_rss=0;self.first_sample=None
    def sample(self,rows,preview_bytes=0,force=False,label='capture'):
        now=time.monotonic_ns()
        if force or now>=self.next_ns:
            self.samples.append(dict(ns=now,rss_bytes=rss_bytes(),retained_rows=rows,
                retained_preview_bytes=preview_bytes,gc_count=list(gc.get_count()),label=label))
            self.total_samples+=1
            if self.first_sample is None:self.first_sample=self.samples[-1]
            self.peak_rss=max(self.peak_rss,self.samples[-1]['rss_bytes'] or 0)
            self.next_ns=now+self.interval_ns
    def result(self):
        return dict(samples=list(self.samples),automatic_gc_enabled=gc.isenabled(),total_samples=self.total_samples,first_sample=self.first_sample,peak_rss_bytes=self.peak_rss)
