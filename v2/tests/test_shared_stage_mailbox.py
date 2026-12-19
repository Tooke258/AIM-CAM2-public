from pathlib import Path
import multiprocessing as mp
import sys
import threading
import time
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from shared_stage_mailbox import SharedStageMailbox, PACKET


def sample(i):
    return dict(frame=i % 7, pts=i*512, time_base=[1, 15360], time_s=i/30)


def publish(channel, i):
    lease = channel.acquire_write(sample(i)['frame'])
    channel.publish(lease, sample(i), [10, 20, 30, 40, 50, 5], .25, .125)
    return lease


def read_process(channel, pixels, heads, connection, count):
    try:
        for i in range(count):
            lease, source, timing = channel.claim()
            assert lease.sequence == i and source == sample(i)
            assert list(pixels[lease.slot*8:lease.slot*8+8]) == [i]*8
            assert list(heads[lease.slot*6:lease.slot*6+6]) == [i+1000]*6
            if i % 5 == 0:
                time.sleep(.001)
            assert list(pixels[lease.slot*8:lease.slot*8+8]) == [i]*8
            channel.release(lease)
        assert channel.claim() is None
        connection.send(('ok', count))
    except BaseException as error:
        channel.stop()
        connection.send(('error', repr(error)))
    finally:
        connection.close()


class StageMailboxTests(unittest.TestCase):
    def make(self):
        return SharedStageMailbox(mp.get_context('spawn'))

    def test_fixed_packet_preserves_current_source_and_timing(self):
        channel = self.make()
        publish(channel, 9)
        lease, source, timing = channel.claim()
        self.assertEqual(source, sample(9))
        self.assertEqual(timing, dict(offer_ns=20, a_done_ns=50, source_due_ns=5,
                                     backpressure_ms=.00001, copy_ms=.00001, prep_ms=.00002,
                                     a_ms=.00003, npu_forward_ms=.25, npu_decode_ms=.125))
        channel.release(lease)
        channel.finish()
        self.assertIsNone(channel.claim())

    def test_generation_rejects_old_lease_even_with_repeated_frame_id(self):
        channel = self.make()
        old = None
        for i in [0, 7, 14, 21]:
            publish(channel, i)
            lease, _, _ = channel.claim()
            if old:
                with self.assertRaises(RuntimeError):
                    channel.release(old)
            channel.release(lease)
            old = lease
        channel.finish()
        self.assertIsNone(channel.claim())
        with self.assertRaises(RuntimeError):
            channel.acquire_write(0)

    def test_two_inflight_slots_apply_backpressure_until_read_release(self):
        channel = self.make()
        publish(channel, 0)
        held, _, _ = channel.claim()
        publish(channel, 1)
        acquired = threading.Event()
        def third():
            lease = channel.acquire_write(sample(2)['frame'])
            acquired.set()
            channel.publish(lease, sample(2), [10, 20, 30, 40, 50, 0], 1., 2.)
        thread = threading.Thread(target=third)
        thread.start()
        try:
            self.assertFalse(acquired.wait(.03))
            channel.release(held)
            self.assertTrue(acquired.wait(2))
            thread.join(2)
            for i in [1, 2]:
                lease, source, _ = channel.claim()
                self.assertEqual(source, sample(i))
                channel.release(lease)
        finally:
            channel.stop()
            thread.join(2)

    def test_spawned_consumer_never_reads_overwritten_pixels_or_heads(self):
        context = mp.get_context('spawn')
        channel = SharedStageMailbox(context)
        pixels = context.RawArray('q', 16)
        heads = context.RawArray('q', 12)
        receive, send = context.Pipe(duplex=False)
        child = context.Process(target=read_process, args=(channel, pixels, heads, send, 120))
        child.start()
        send.close()
        try:
            for i in range(120):
                lease = channel.acquire_write(sample(i)['frame'])
                pixels[lease.slot*8:lease.slot*8+8] = [i]*8
                heads[lease.slot*6:lease.slot*6+6] = [i+1000]*6
                channel.publish(lease, sample(i), [10, 20, 30, 40, 50, 0], 1., 2.)
            channel.finish()
            self.assertTrue(receive.poll(10))
            self.assertEqual(receive.recv(), ('ok', 120))
            child.join(5)
            self.assertEqual(child.exitcode, 0)
        finally:
            channel.stop()
            if child.is_alive():
                child.terminate()
                child.join(5)
            receive.close()

    def test_corrupt_header_is_rejected(self):
        channel = self.make()
        publish(channel, 0)
        # Header sequence differs from the protected slot generation metadata.
        packet = list(PACKET.unpack_from(channel.packets))
        packet[1] += 1
        PACKET.pack_into(channel.packets, 0, *packet)
        with self.assertRaises(RuntimeError):
            channel.claim()
        self.assertTrue(channel.stopped.is_set())

    def test_stop_and_invalid_publish_are_explicit(self):
        channel = self.make()
        lease = channel.acquire_write(0)
        with self.assertRaises(ValueError):
            channel.publish(lease, sample(1), [10, 20, 30, 40, 50, 0], 1., 2.)
        channel.stop()
        with self.assertRaises(RuntimeError):
            channel.claim()

    def test_timed_producer_wait_does_not_consume_a_permit(self):
        channel = self.make()
        publish(channel, 0)
        publish(channel, 1)
        with self.assertRaises(TimeoutError):
            channel.acquire_write(2, timeout=.01)
        held, _, _ = channel.claim()
        channel.release(held)
        lease = channel.acquire_write(2, timeout=.1)
        self.assertEqual(lease.sequence, 2)
        channel.stop()
