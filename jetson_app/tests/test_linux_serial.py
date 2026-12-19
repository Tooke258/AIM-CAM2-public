"""Linux pseudo-terminal only: verifies the native owner without real hardware."""
import os
from pathlib import Path
import sys
import threading
import time
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from controller import ControllerBuffer,SerialStatusSource


@unittest.skipUnless(os.name=='posix','Linux pseudo-terminal test')
class NativeSerialTests(unittest.TestCase):
    def test_status_only_poll_and_port_release(self):
        import pty,select
        master,slave=pty.openpty();path=os.ttyname(slave)
        stop=threading.Event();queries=[]
        response=b'''Motor CAN1 : feedback OK\r
CAN1 diagnostics : bus-off=0\r
Motor drive : enabled, fault=0x00\r
Beam zero : set\r
Enabled : Yes\r
Angle : yaw:-0.037 rad, pitch:0 rad\r
QGimbal:/$ '''
        def emulator():
            pending=b''
            while not stop.is_set():
                try:
                    if not select.select([master],[],[],.02)[0]:continue
                    pending+=os.read(master,4096)
                    while b'\r' in pending:
                        command,pending=pending.split(b'\r',1);queries.append(command)
                        os.write(master,response)
                except OSError:stop.wait(.01)
        thread=threading.Thread(target=emulator,daemon=True);thread.start()
        source=None
        try:
            buffer=ControllerBuffer();source=SerialStatusSource(buffer,path,60)
            deadline=time.monotonic()+3
            while buffer.snapshot()[1]['accepted']<5 and time.monotonic()<deadline:time.sleep(.01)
            self.assertGreaterEqual(buffer.snapshot()[1]['accepted'],5)
            source.close();source=None
            self.assertEqual(set(queries),{b'status'})
            fd=os.open(path,os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK);os.close(fd)
        finally:
            if source:source.close()
            stop.set();thread.join(1);os.close(slave);os.close(master)


if __name__=='__main__':unittest.main()
