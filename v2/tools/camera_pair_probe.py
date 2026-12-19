"""Opt-in fixed-RAM timing of both SDK reads and frame release. No camera I/O.

Wall minus thread CPU includes several kinds of wait, not just runqueue time.
SDK timestamps are read-call boundaries supplied by the camera adapter, never
exposure timestamps. All records are saved only after the capture window.
"""
import json
import os
from pathlib import Path
import threading
import time
import numpy as np

MARKS=('entry','first_enter','first_return','first_close_begin','first_close_end',
       'second_enter','second_return','roi_begin','roi_end','second_close_begin','second_close_end','exit')
SDK=('first_sdk_start','first_sdk_return','second_sdk_start','second_sdk_return')
SCHED_MARKS=('entry','first_return','second_return','exit')
COLUMNS=tuple(v for name in MARKS for v in (name+'_ns',name+'_cpu_ns'))+SDK+tuple(
    name+'_sched_'+kind for name in SCHED_MARKS for kind in ('runtime_ns','runqueue_ns','slices'))
INDEX={name:i for i,name in enumerate(COLUMNS)}


class CameraPairProbe:
    def __init__(self,capacity,*,clock=time.monotonic_ns,cpu_clock=time.thread_time_ns,scheduler=None,ignore_initial_pairs=0):
        if type(capacity) is not int or not 1<=capacity<=200000:raise ValueError('Invalid pair probe capacity')
        if type(ignore_initial_pairs) is not int or ignore_initial_pairs<0:raise ValueError('Invalid warmup pair count')
        self.data=np.zeros((capacity,len(COLUMNS)),np.int64)
        self.data.fill(0)  # Fault writable pages in before the measured window.
        self.clock,self.cpu_clock=clock,cpu_clock;self.scheduler=scheduler
        self.count=0;self.row=None;self.owner_tid=None;self.saved=False
        self.ignore_initial_pairs=ignore_initial_pairs;self.maximum_interval_ns=0;self.maximum_index=None

    def begin(self):
        if self.row is not None:raise RuntimeError('Previous pair incomplete')
        if self.count>=len(self.data):raise RuntimeError('Camera pair probe capacity exhausted')
        tid=threading.get_native_id()
        if self.owner_tid is None:self.owner_tid=tid
        if tid!=self.owner_tid:raise RuntimeError('Probe owner thread changed')
        self.row=self.data[self.count];self.mark('entry')

    def mark(self,name):
        if self.row is None:raise RuntimeError('No active camera pair')
        if name not in MARKS:raise ValueError('Unknown camera stage')
        self.row[INDEX[name+'_ns']]=self.clock()
        self.row[INDEX[name+'_cpu_ns']]=self.cpu_clock()
        if self.scheduler is not None and name in SCHED_MARKS:
            for key,value in zip(('runtime_ns','runqueue_ns','slices'),self.scheduler.read()):
                self.row[INDEX[name+'_sched_'+key]]=value

    def sdk(self,which,start_ns,return_ns):
        if self.row is None or which not in ('first','second'):raise ValueError('No active SDK stage')
        if type(start_ns) is not int or type(return_ns) is not int or not 0<=start_ns<=return_ns:
            raise ValueError('Invalid SDK clock boundaries')
        self.row[INDEX[which+'_sdk_start']]=start_ns
        self.row[INDEX[which+'_sdk_return']]=return_ns

    def finish(self):
        self.mark('exit')
        if self.count>self.ignore_initial_pairs:
            interval=int(self.row[INDEX['second_sdk_return']])-int(self.data[self.count-1,INDEX['second_sdk_return']])
            if interval>self.maximum_interval_ns:self.maximum_interval_ns=interval;self.maximum_index=self.count
        self.count+=1;self.row=None

    def snapshot(self):
        index=self.maximum_index
        out=dict(complete_pairs=self.count,ignored_warmup_pairs=self.ignore_initial_pairs,
            maximum_interval_ms=self.maximum_interval_ns/1e6,maximum_pair_index=index)
        if index is not None:
            row=self.data[index];gap=decompose_pair_gap(self.data[index-1],row)
            out['worst_stages_ms']={k:v/1e6 for k,v in gap['stages_ns'].items()}
        return out

    def save(self,directory):
        if self.saved:return
        directory=Path(directory)
        incomplete=self.row is not None
        rows=self.count+int(incomplete)
        with (directory/'camera-pairs.npy').open('xb') as file:np.save(file,self.data[:rows],allow_pickle=False)
        metadata=dict(schema='aim-camera-pair-probe-v1',columns=COLUMNS,capacity=len(self.data),
            complete_pairs=self.count,incomplete_final_pair=incomplete,allocated_bytes=self.data.nbytes,
            saved_rows=rows,owner_tid=self.owner_tid,scheduler_available=self.scheduler is not None,
            timestamp_reference='SDK read-call boundaries, not exposure',
            cpu_note='adjacent thread CPU and wall samples; wall-minus-CPU is not solely scheduler wait',
            recording='fixed RAM array, no per-pair file I/O; post-capture npy save')
        metadata['online_summary']=self.snapshot()
        with (directory/'camera-pairs.json').open('x',encoding='utf-8') as file:json.dump(metadata,file,indent=2);file.write('\n')
        self.saved=True


def decompose_pair_gap(previous,current):
    """Exact same-device selected-read interval partition, in integer ns."""
    p,c=previous,current
    points=[('previous_selected_return',p[INDEX['second_sdk_return']]),
        ('previous_source_exit',p[INDEX['exit_ns']]),('current_entry',c[INDEX['entry_ns']]),
        ('first_enter',c[INDEX['first_enter_ns']]),('first_sdk_start',c[INDEX['first_sdk_start']]),
        ('first_sdk_return',c[INDEX['first_sdk_return']]),('first_return',c[INDEX['first_return_ns']]),
        ('first_close_begin',c[INDEX['first_close_begin_ns']]),('first_close_end',c[INDEX['first_close_end_ns']]),
        ('second_enter',c[INDEX['second_enter_ns']]),('second_sdk_start',c[INDEX['second_sdk_start']]),
        ('second_sdk_return',c[INDEX['second_sdk_return']])]
    if any(a[1]<=0 for a in points) or any(a[1]>b[1] for a,b in zip(points,points[1:])):
        raise ValueError('Missing or unordered camera pair events')
    stages={b[0]:int(b[1])-int(a[1]) for a,b in zip(points,points[1:])}
    interval=int(points[-1][1])-int(points[0][1])
    if sum(stages.values())!=interval:raise AssertionError('Camera gap partition mismatch')
    return dict(selected_interval_ns=interval,stages_ns=stages)
