import gc,sys,unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from tracking_runtime import compact_observation,prepare_collection,RuntimeMemory,CaptureGcWindow
import weakref


class RuntimeTests(unittest.TestCase):
    def test_cycle_window_keeps_reference_counting_and_collects_cycles_afterward(self):
        original=gc.isenabled()
        class Item:pass
        try:
            gc.enable();window=CaptureGcWindow(True);window.start()
            self.assertFalse(gc.isenabled())
            flat=Item();flat_ref=weakref.ref(flat);del flat
            self.assertIsNone(flat_ref())
            cyclic=Item();cyclic.loop=cyclic;cycle_ref=weakref.ref(cyclic);del cyclic
            self.assertIsNotNone(cycle_ref())
            result=window.finish()
            self.assertTrue(gc.isenabled());self.assertIsNone(cycle_ref())
            self.assertTrue(result['original_enabled']);self.assertFalse(result['capture_enabled'])
            self.assertTrue(result['restored_enabled'])
            self.assertGreater(result['post_capture_collection']['collected'],0)
            self.assertIs(window.finish(),result)
        finally:
            gc.enable() if original else gc.disable()
    def test_cycle_window_restores_disabled_original_and_exception_cleanup(self):
        original=gc.isenabled()
        try:
            for enabled in [False,True]:
                gc.enable() if enabled else gc.disable()
                window=CaptureGcWindow(True)
                try:
                    window.start();raise ValueError('capture failed')
                except ValueError:pass
                finally:window.finish(collect=False)
                self.assertEqual(gc.isenabled(),enabled)
                self.assertIsNone(window.info['post_capture_collection'])
        finally:
            gc.enable() if original else gc.disable()
    def test_compaction_preserves_measurement_objects_and_selected_box(self):
        row=dict(frame=7,raw_glint_center=[1.125,2.25],coarse_center=[2.,3.],
            chosen_coarse=dict(box=[0.,0.,10.,10.],confidence=.75),state='COARSE',
            reason='current_white_glint',prediction_used=False,candidates=[{}],glint=dict(candidates=[{}]))
        kept={k:v for k,v in row.items() if k not in ('candidates','glint')}
        self.assertIs(compact_observation(row),row)
        self.assertEqual(row,kept)
        for key in kept:self.assertIs(row[key],kept[key])
    def test_compaction_is_idempotent(self):
        row={'frame':1,'raw_glint_center':None};compact_observation(row);compact_observation(row)
        self.assertEqual(row,{'frame':1,'raw_glint_center':None})
    def test_precollection_never_disables_gc_and_default_does_not_collect(self):
        state=gc.isenabled()
        with patch('tracking_runtime.gc.collect',return_value=3) as collect:
            self.assertIsNone(prepare_collection(False)['collected']);collect.assert_not_called()
            self.assertEqual(prepare_collection(True)['collected'],3);collect.assert_called_once_with()
        self.assertEqual(gc.isenabled(),state)
    def test_memory_probe_sampling_and_force(self):
        with patch('tracking_runtime.time.monotonic_ns',side_effect=[0,1,10]),patch('tracking_runtime.rss_bytes',return_value=1024):
            probe=RuntimeMemory(10);probe.sample(0,force=True);probe.sample(1);probe.sample(2,30)
        self.assertEqual([r['retained_rows'] for r in probe.samples],[0,2])
        self.assertEqual(probe.samples[-1]['retained_preview_bytes'],30)
