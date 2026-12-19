from pathlib import Path
import sys,tempfile,json,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'maixcam2_viewfinder_app'),str(ROOT/'maixcam2_glint_app'),str(ROOT/'tools')]
from preview_core import Viewport,selection,save_roi,ZOOMS
from roi_geometry import validate_roi,from_settings
from glint_settings import DEFAULTS,apply_edit
from preview_ui import chrome,hit

class ViewfinderTests(unittest.TestCase):
    def test_zoom_windows_remain_even_and_exactly_16_9(self):
        v=Viewport()
        for zoom in ZOOMS:
            v.zoom=zoom
            for point in [[0,0],[1920,1080],[123,983],[960,540]]:
                v.focus=point;x,y,w,h=v.window()
                self.assertTrue(all(k%2==0 for k in (x,y,w,h)))
                self.assertEqual(w*9,h*16);self.assertGreaterEqual(x,0);self.assertLessEqual(x+w,1920)
                self.assertGreaterEqual(y,0);self.assertLessEqual(y+h,1080)
    def test_source_screen_round_trip_with_zoom_and_offset(self):
        v=Viewport();v.zoom=4;v.focus=[1300,300]
        for p in [(0,60),(320,240),(639,419)]:
            q=v.source(*p);r=v.screen(q)
            for actual,want in zip(r,p):self.assertAlmostEqual(actual,want)
        self.assertIsNone(v.source(20,50));self.assertIsNone(v.source(640,200))
    def test_pan_uses_original_window_and_clamps(self):
        v=Viewport();v.zoom=2;original=v.window()
        v.pan(original,100,0);self.assertEqual(v.window()[0],330)
        v.pan(original,200,0);self.assertEqual(v.window()[0],180)
        v.pan(original,10000,-10000);self.assertEqual(v.window()[:2],[0,540])
    def test_fit_contains_roi_and_full_resets(self):
        v=Viewport()
        for roi in [[0,430,1920,260],[400,460,1300,260],[1200,100,64,64],[1856,1016,64,64]]:
            v.fit_roi(roi);x,y,w,h=v.window();rx,ry,rw,rh=roi
            self.assertTrue(x<=rx and y<=ry and x+w>=rx+rw and y+h>=ry+rh)
        v.full();self.assertEqual(v.window(),[0,0,1920,1080])
    def test_draw_selection_reverse_min_size_and_frame_edges(self):
        self.assertEqual(selection([1800,700],[100,431]),[100,430,1700,270])
        self.assertEqual(selection([1919,1079],[1918,1078]),[1856,1016,64,64])
        self.assertEqual(selection([0,0],[1920,1080]),[0,0,1920,1080])
    def test_roi_save_merges_latest_values_and_noop_preserves_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'settings.json';current=dict(DEFAULTS,port=19999,output_enabled=False,future={'x':1})
            original=json.dumps(current,separators=(',',':')).encode();p.write_bytes(original)
            self.assertFalse(save_roi(p,from_settings(current)));self.assertEqual(p.read_bytes(),original)
            self.assertTrue(save_roi(p,[0,430,1920,260]))
            got=json.loads(p.read_text());self.assertEqual(got['port'],19999);self.assertFalse(got['output_enabled'])
            self.assertEqual(got['future'],{'x':1});self.assertEqual(from_settings(got),[0,430,1920,260])
            saved=p.read_bytes()
            with self.assertRaises(ValueError):save_roi(p,[0,430,1922,260])
            self.assertEqual(p.read_bytes(),saved)
    def test_numeric_editor_reuses_existing_auto_fit_rules(self):
        s=apply_edit(dict(DEFAULTS),'roi_w','1920');self.assertEqual(from_settings(s),[0,460,1920,260])
        s=apply_edit(s,'roi_x','1800');self.assertEqual(from_settings(s),[1800,460,120,260])
    def test_buttons_do_not_intercept_camera_area_or_coordinates(self):
        image=chrome([0,430,1920,260],2,59.9,True,True,False)
        self.assertEqual(image.shape,(480,640,3));self.assertIsNone(hit(200,200))
        self.assertEqual(hit(580,450),'save');self.assertEqual(hit(580,25),'exit')

if __name__=='__main__':unittest.main()
