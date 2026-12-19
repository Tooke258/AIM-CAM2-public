"""Opt-in thread CPU/wall counters; wall minus CPU is not uniquely scheduler wait."""
from pathlib import Path
import time
try:
    import resource
except ImportError:
    resource = None


def thread_snapshot():
    result = {}
    if resource is not None and hasattr(resource, 'RUSAGE_THREAD'):
        usage = resource.getrusage(resource.RUSAGE_THREAD)
        result.update(minor_faults=usage.ru_minflt, major_faults=usage.ru_majflt,
                      voluntary_switches=usage.ru_nvcsw, involuntary_switches=usage.ru_nivcsw)
    try:
        runtime, waiting, slices = map(int, Path('/proc/thread-self/schedstat').read_text().split()[:3])
        result.update(sched_runtime_ns=runtime, sched_runqueue_ns=waiting, sched_slices=slices)
    except (OSError, ValueError):
        pass
    return result


class StageProfile:
    def __init__(self, snapshot=thread_snapshot):
        self.snapshot = snapshot
        self.stages = {}
        self.environment = []
        self.next_environment = 0

    @staticmethod
    def stamp(wall_ns=None):
        return (time.monotonic_ns() if wall_ns is None else wall_ns, time.thread_time_ns())

    def begin(self, frame):
        self.frame = frame
        self.stages = {}
        self.before = self.snapshot()
        now = time.monotonic_ns()
        if now >= self.next_environment:
            sample = dict(ns=now)
            paths = dict(cpu0_khz='/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq',
                         cpu1_khz='/sys/devices/system/cpu/cpu1/cpufreq/scaling_cur_freq',
                         temperature_mC='/sys/class/thermal/thermal_zone0/temp',
                         sched_schedstats='/proc/sys/kernel/sched_schedstats')
            for key, path in paths.items():
                try: sample[key] = int(Path(path).read_text().strip())
                except (OSError, ValueError): sample[key] = None
            self.environment.append(sample)
            self.next_environment = now+1000000000

    def record(self, name, begin, end):
        row = self.stages.setdefault(name, dict(wall_ms=0., thread_cpu_ms=0., wall_minus_thread_cpu_ms=0., calls=0))
        wall, cpu = (end[0]-begin[0])/1e6, (end[1]-begin[1])/1e6
        row['wall_ms'] += wall
        row['thread_cpu_ms'] += cpu
        row['wall_minus_thread_cpu_ms'] += wall-cpu
        row['calls'] += 1

    def finish(self):
        after = self.snapshot()
        delta = {key: after[key]-value for key,value in self.before.items() if key in after}
        return dict(frame=self.frame, stages=self.stages, thread_counters=delta)
