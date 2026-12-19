import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from prepare_fixtures import normalize_motion_truth


class FixtureLabelsTest(unittest.TestCase):
    def test_partial_occlusion_is_not_an_invisible_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            output=Path(directory)
            for name in ['static','motion','occlusion','long_occlusion']:
                with (output/f'{name}.csv').open('w',newline='') as f:
                    w=csv.writer(f);w.writerow(['frame','time_s','x','y','radius','visible'])
                    for frame,visible in [(0,1),(70,0),(135,0),(139,0),(140,1)]:
                        w.writerow([frame,frame/30,400,300,21,visible])
            normalize_motion_truth(output)
            for name in ['static','motion','occlusion','long_occlusion']:
                with (output/f'{name}.csv').open(newline='') as f:rows=list(csv.DictReader(f))
                self.assertEqual(rows[0]['arc_degrees'],'360')
                self.assertEqual(rows[1]['arc_degrees'],'0')
                for row in rows[2:4]:
                    self.assertEqual(row['arc_degrees'],'180' if name=='occlusion' else '0')
                    self.assertEqual(row['visible'],'1' if name=='occlusion' else '0')
                    self.assertEqual(row['x'],'400')


if __name__=='__main__':unittest.main()
