import ctypes as ct
from pathlib import Path
import sys,unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from ivps_front_native import IvpsFront


class Function:
    def __init__(self,body):self.body=body
    def __call__(self,*args):return self.body(*args)


class Backend:
    def __init__(self):
        self.closes=0;self.reads=0;self.error=0
        self.aim_ivps_front_abi=Function(lambda:1)
        self.aim_ivps_open=Function(lambda g,c:123)
        self.aim_ivps_close=Function(self.close)
        self.aim_ivps_read=Function(self.read)
        self.aim_ivps_prepare=Function(lambda *args:self.error)
    def close(self,context):self.closes+=1
    def read(self,context,roi,roi_size,rgb,rgb_size,meta,meta_count,timeout,hardware):
        self.reads+=1
        fields=(ct.c_uint64*10).from_address(meta)
        fields[0]=42;fields[1]=99
        return self.error


class IvpsFrontTests(unittest.TestCase):
    def test_metadata_and_close_are_owned(self):
        backend=Backend()
        with patch('ivps_front_native.ct.CDLL',return_value=backend):
            with IvpsFront('test.so') as front:
                m=front.read(np.empty((390,1300),np.uint8))
                self.assertEqual((m['sequence'],m['driver_pts']),(42,99))
                front.read(np.empty((390,1300),np.uint8))
                self.assertEqual(m['sequence'],42)
            front.close()
            self.assertEqual(backend.closes,1)
            with self.assertRaises(RuntimeError):front.read(np.empty((390,1300),np.uint8))
    def test_invalid_destination_never_enters_native_code(self):
        backend=Backend()
        with patch('ivps_front_native.ct.CDLL',return_value=backend),IvpsFront('test.so') as front:
            for array in (np.zeros((260,1300,3),np.uint8),np.zeros((390,1300),np.float64),np.zeros((390,1300),np.uint8)[:,::-1]):
                with self.assertRaises(ValueError):front.read(array)
            self.assertEqual(backend.reads,0)
    def test_native_error_closes_context_and_reports_metadata(self):
        backend=Backend();backend.error=-123
        with patch('ivps_front_native.ct.CDLL',return_value=backend):
            with self.assertRaisesRegex(RuntimeError,'ffffff85'):
                with IvpsFront('test.so') as front:front.read(np.empty((390,1300),np.uint8))
        self.assertEqual(backend.closes,1)
    def test_success_return_with_stale_image_is_rejected(self):
        backend=Backend()
        with patch('ivps_front_native.ct.CDLL',return_value=backend),IvpsFront('test.so') as front:
            with self.assertRaisesRegex(RuntimeError,'input-liveness/color preflight failed'):
                front.validate_hardware()
