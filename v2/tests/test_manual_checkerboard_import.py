"""Manual originals must remain byte-identical and must not mix image modes."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from import_manual_checkerboard import import_session


def image():
    gray=np.full((480,640),240,np.uint8)
    for y in range(7):
        for x in range(9):gray[80+y*40:80+(y+1)*40,120+x*40:120+(x+1)*40]=20 if (x+y)%2==0 else 240
    return gray


class ManualImport(unittest.TestCase):
    def test_original_bytes_and_unknown_time_mode_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);source=base/'source';source.mkdir();target=base/'prepared'
            ok,data=cv2.imencode('.jpg',image());self.assertTrue(ok)
            original=source/'棋盘.jpg';original.write_bytes(data.tobytes())
            report=import_session(source,target,24.,(640,480))
            self.assertEqual((target/'view_0000.jpg').read_bytes(),original.read_bytes())
            self.assertEqual(report['supported_grid_candidates'],1)
            self.assertTrue((target/'overlays/view_0000.jpg').is_file())
            self.assertEqual(len(list(target.glob('*.jpg'))),1)
            session=json.loads((target/'session.json').read_text())
            self.assertFalse(session['exposure_timestamp_valid']);self.assertFalse(session['mode_equivalence_to_sdk_verified'])
            self.assertEqual(session['square_mm'],24.)

    def test_mixed_resolution_rejected_before_output_created(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);source=base/'source';source.mkdir();target=base/'prepared'
            for name,gray in [('a.jpg',image()),('b.jpg',cv2.resize(image(),(320,240)))]:
                ok,data=cv2.imencode('.jpg',gray);self.assertTrue(ok);(source/name).write_bytes(data.tobytes())
            with self.assertRaises(ValueError):import_session(source,target,24.,(640,480))
            self.assertFalse(target.exists())


if __name__=='__main__':unittest.main()
