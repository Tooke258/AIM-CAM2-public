"""Known independent strip geometry under touching tools and missing columns."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from trough_strip_reference import detect_trough_strip
from trough_width_reference import detect_trough_edges,local_trough_width


def scene(tool_width=0,ball=True):
    yy,xx=np.mgrid[:420,:1440];curve=.00003*(xx-720.)**2
    image=np.where((xx>=80)&(xx<=1360)&(yy>=100+curve)&(yy<=260+curve),220,30).astype(np.uint8)
    if ball:cv2.circle(image,(700,185),45,65,-1)
    if tool_width:image[:200,720-tool_width//2:720+tool_width//2]=230
    return image


class Strip(unittest.TestCase):
    def test_touching_tool_no_longer_invalidates_whole_trough(self):
        image=scene(tool_width=24);roi=[0,0,1440,420]
        self.assertFalse(detect_trough_edges(image,roi)['valid'])
        f=detect_trough_strip(image,roi);self.assertTrue(f['valid'],f.get('reason'))
        self.assertAlmostEqual(local_trough_width(f,[700.,185.]),160.,delta=2.)
        self.assertFalse(f['edge_identity_qualified'])

    def test_ball_size_not_consumed_by_reference(self):
        frames=[detect_trough_strip(scene(ball=b),[0,0,1440,420]) for b in [False,True]]
        self.assertTrue(all(f['valid'] for f in frames))
        widths=[local_trough_width(f,[1000.,185.]) for f in frames]
        self.assertLess(abs(widths[0]-widths[1]),1.)

    def test_long_occluded_interval_does_not_supply_width(self):
        f=detect_trough_strip(scene(tool_width=280),[0,0,1440,420]);self.assertTrue(f['valid'],f.get('reason'))
        self.assertGreaterEqual(len(f['x_support_intervals']),2)
        self.assertIsNone(local_trough_width(f,[720.,185.]))
        self.assertIsNotNone(local_trough_width(f,[1100.,185.]))

    def test_empty_clipped_and_two_separate_strips_rejected(self):
        images=[np.full((420,1440),30,np.uint8),np.full((420,1440),220,np.uint8)]
        two=np.full((420,1440),30,np.uint8);two[80:140,80:1360]=220;two[270:330,80:1360]=220;images.append(two)
        for image in images:self.assertFalse(detect_trough_strip(image,[0,0,1440,420])['valid'])


if __name__=='__main__':unittest.main()
