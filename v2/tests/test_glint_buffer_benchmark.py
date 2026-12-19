from pathlib import Path
import sys
import gc
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from benchmark_glint_buffers import repeat_trace, annotate_gc
from gc_timing_probe import GcTimingProbe


class BufferBenchmarkTests(unittest.TestCase):
    def test_replay_keeps_source_and_resets_tracking_gap(self):
        image = np.zeros((2, 2, 3), np.uint8)
        samples = [(dict(frame=i, pts=i*10, time_base=[1, 300], time_s=i/30), image) for i in range(3)]
        rows = repeat_trace(samples, 3)
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(im is image for _, im in rows))
        self.assertTrue(all(b[0]['time_s'] > a[0]['time_s'] for a, b in zip(rows, rows[1:])))
        self.assertAlmostEqual(rows[3][0]['time_s']-rows[2][0]['time_s'], 1.)
        self.assertEqual([s['pts'] for s, _ in rows], [0, 10, 20]*3)
        self.assertEqual([s['time_s'] for s, _ in samples], [0, 1/30, 2/30])

    def test_gc_probe_restores_callbacks_and_policy(self):
        before = list(gc.callbacks)
        enabled = gc.isenabled()
        probe = GcTimingProbe()
        try:
            probe.start()
            cycle = []
            cycle.append(cycle)
            del cycle
            gc.collect()
        finally:
            data = probe.stop()
        self.assertEqual(gc.callbacks, before)
        self.assertEqual(gc.isenabled(), enabled)
        self.assertTrue(any(e['collected'] >= 1 for e in data['events']))

    def test_gc_overlap_uses_processing_stages(self):
        row = dict(offer_ns=1000000, a_done_ns=3000000, queue_ms=1., done_ns=6000000)
        run = dict(rows=[row], gc_profiles={worker: dict(events=[dict(begin_ns=begin, end_ns=end, ms=(end-begin)/1e6, collected=1, generation=0)])
                                          for worker, begin, end in [('a', 2000000, 5000000), ('b', 3000000, 5000000)]})
        result = annotate_gc(run)
        self.assertEqual(result['rows'][0]['gc_a_ms'], 1.)
        self.assertEqual(result['rows'][0]['gc_b_ms'], 1.)
