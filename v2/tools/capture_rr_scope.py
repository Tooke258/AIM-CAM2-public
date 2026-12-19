"""Opt-in experiment: reversible RR minimum priority for one CPU1 owner TID.

Never changes a process-wide policy, affinity, nice or kernel RT budget.
Create SDK/helper threads before using this scope. No production default uses it.
"""
import os
import threading
from light_schedule import thread_inventory


class CaptureRrScope:
    def __init__(self,*,backend=os,inventory=thread_inventory,record=lambda value:None):
        self.os=backend;self.inventory=inventory;self.record=record;self.info=None

    def start(self):
        if self.info is not None:raise RuntimeError('RR scope cannot be reused')
        policy=self.os.sched_getscheduler(0);priority=self.os.sched_getparam(0).sched_priority
        affinity=sorted(self.os.sched_getaffinity(0))
        if affinity!=[1] or policy!=self.os.SCHED_OTHER or priority!=0:
            raise RuntimeError('RR experiment requires a normal owner already pinned to CPU1')
        minimum=self.os.sched_get_priority_min(self.os.SCHED_RR)
        if minimum!=1:raise RuntimeError('Expected Linux RR minimum priority 1')
        self.info=dict(pid=self.os.getpid(),tid=threading.get_native_id(),
            before=dict(policy=policy,priority=priority,affinity=affinity),
            requested=dict(policy=self.os.SCHED_RR,priority=minimum),restored=False,
            threads_before=self.inventory())
        self.record(self.info)  # Recovery metadata exists before changing policy.
        try:
            self.os.sched_setscheduler(0,self.os.SCHED_RR,self.os.sched_param(minimum))
            self.info['during']=dict(policy=self.os.sched_getscheduler(0),priority=self.os.sched_getparam(0).sched_priority)
            if self.info['during']!=self.info['requested']:raise RuntimeError('RR readback mismatch')
            self.info['threads_during']=self.inventory();self.record(self.info)
        except BaseException:
            self.finish();raise
        return self.info

    def finish(self):
        if self.info is None or self.info['restored']:return self.info
        if threading.get_native_id()!=self.info['tid']:raise RuntimeError('RR restore requires original owner TID')
        before=self.info['before']
        self.os.sched_setscheduler(0,before['policy'],self.os.sched_param(before['priority']))
        self.info['after']=dict(policy=self.os.sched_getscheduler(0),priority=self.os.sched_getparam(0).sched_priority)
        self.info['restored']=self.info['after']=={k:before[k] for k in ('policy','priority')}
        self.info['threads_after']=self.inventory();self.record(self.info)
        if not self.info['restored']:raise RuntimeError('RR owner restoration failed')
        return self.info
