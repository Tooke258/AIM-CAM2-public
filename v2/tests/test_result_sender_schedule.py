"""Socket ownership must retain/restore its own priority without modifying main."""
from pathlib import Path
import socket,sys,tempfile,threading,time,unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import glint_result_stream as stream


class Priority:
    calls=[];fail=False
    def __init__(self,requested):self.requested=requested;self.info=None
    def start(self):
        self.calls.append(('start',threading.get_native_id()))
        self.info=dict(before=0,during=self.requested,restored=False)
        if self.fail:raise PermissionError('priority denied')
        return self.info
    def finish(self):
        self.calls.append(('finish',threading.get_native_id()))
        if self.info:self.info.update(after=0,restored=True)
        return self.info


class SenderScheduleTests(unittest.TestCase):
    def setUp(self):Priority.calls=[]

    def run_sender(self,enabled=True,nice=-10):
        with tempfile.TemporaryDirectory() as tmp,patch.object(stream,'NiceScope',Priority):
            with socket.socket() as free:
                free.bind(('127.0.0.1',0));port=free.getsockname()[1]
            pub=stream.ResultPublisher(dict(enabled=enabled,bind='127.0.0.1',port=port,worker_nice=nice),Path(tmp)/'status.json',{})
            try:
                deadline=time.monotonic()+2
                while time.monotonic()<deadline and not (pub.worker_priority or pub.closed):time.sleep(.001)
            finally:result=pub.close()
            self.assertFalse(pub.thread.is_alive())
            return result

    def test_only_sender_thread_changes_nice_and_restores_on_close(self):
        result=self.run_sender()
        self.assertEqual(result['counters']['errors'],0)
        self.assertTrue(result['worker_priority']['restored'])
        self.assertEqual([c[0] for c in Priority.calls],['start','finish'])
        tids={c[1] for c in Priority.calls}
        self.assertEqual(len(tids),1);self.assertNotIn(threading.get_native_id(),tids)

    def test_priority_failure_closes_and_restores_owner(self):
        with patch.object(Priority,'fail',True):result=self.run_sender()
        self.assertEqual(result['state'],'failed');self.assertEqual(result['counters']['errors'],1)
        self.assertTrue(result['worker_priority']['restored']);self.assertIn('priority denied',result['error'])

    def test_legacy_default_and_disabled_output_do_not_touch_priority(self):
        self.run_sender(nice=None);self.run_sender(enabled=False)
        self.assertFalse(Priority.calls)

    def test_invalid_priority_rejected_before_starting_thread(self):
        for nice in (True,False,-20,1,'-10'):
            with self.subTest(nice=nice),self.assertRaises(ValueError):
                stream.ResultPublisher(dict(worker_nice=nice),'unused-status.json',{})


if __name__=='__main__':unittest.main()
