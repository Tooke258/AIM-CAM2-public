"""Scoped collection timings; observes the configured collector without disabling it."""
import gc
from collections import deque
import time


class GcTimingProbe:
    def __init__(self,max_events=None):
        self.events = [] if max_events is None else deque(maxlen=max_events)
        self.event_count=0;self.total_ms=0.;self.max_ms=0.
        self.started = {}
        self.active = False

    def callback(self, phase, info):
        generation = info['generation']
        if phase == 'start':
            self.started[generation] = time.perf_counter_ns()
        else:
            end = time.perf_counter_ns()
            begin = self.started.pop(generation, end)
            self.events.append(dict(generation=generation, begin_ns=begin, end_ns=end,
                                    ms=(end-begin)/1e6, collected=info.get('collected', 0),
                                    uncollectable=info.get('uncollectable', 0)))
            self.event_count+=1;self.total_ms+=(end-begin)/1e6;self.max_ms=max(self.max_ms,(end-begin)/1e6)

    def start(self):
        if self.active:
            raise RuntimeError('Probe already active')
        self.callback_ref = self.callback
        gc.callbacks.append(self.callback_ref)
        self.active = True

    def stop(self):
        if self.active:
            gc.callbacks.remove(self.callback_ref)
            del self.callback_ref
            self.active = False
        return dict(events=list(self.events), total_ms=self.total_ms,event_count=self.event_count,omitted_older_events=self.event_count-len(self.events),max_ms=self.max_ms,
                    enabled=gc.isenabled(), thresholds=list(gc.get_threshold()))
