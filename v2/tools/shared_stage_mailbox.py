"""Two-slot single-producer/single-consumer metadata channel without pickling.

Pixels and NPU heads live in external shared slots. Per-slot semaphores order
their writes/reads and prevent reuse until the consumer releases its lease.
The fixed packet carries current source metadata and timestamps, never truth.
One outstanding lease per role. No dropping, feeder thread, or busy polling.
"""
from dataclasses import dataclass
import struct
import time


FREE, WRITING, READY, READING = range(4)
DATA, END = 1, 0
STATE, SEQUENCE, GENERATION, FRAME = range(4)
PACKET = struct.Struct('<8qd6q2d')


@dataclass(frozen=True)
class StageLease:
    sequence: int
    slot: int
    generation: int
    frame: int


class SharedStageMailbox:
    def __init__(self, context):
        self.packets = context.RawArray('B', 2*PACKET.size)
        self.meta = context.RawArray('q', 2*4)
        self.free = [context.Semaphore(1) for _ in range(2)]
        self.ready = [context.Semaphore(0) for _ in range(2)]
        self.stopped = context.Event()
        # Role-local counters survive spawn; the owner alone updates its role.
        self.write_sequence = 0
        self.read_sequence = 0
        self.writing = None
        self.reading = None
        self.finished = False
        self.ended = False

    def _wait(self, semaphore, timeout=None):
        deadline = None if timeout is None else time.monotonic()+timeout
        while not self.stopped.is_set():
            remaining = .1 if deadline is None else min(.1, deadline-time.monotonic())
            if remaining <= 0:
                raise TimeoutError('Mailbox permit timeout')
            if semaphore.acquire(timeout=remaining):
                if self.stopped.is_set():
                    semaphore.release()
                    break
                return
        raise RuntimeError('Mailbox stopped')

    def _check(self, lease, state):
        if lease.slot not in (0, 1):
            raise RuntimeError('Invalid mailbox slot')
        index = lease.slot*4
        if list(self.meta[index:index+4]) != [state, lease.sequence, lease.generation, lease.frame]:
            raise RuntimeError('Stale lease or invalid mailbox ownership')

    def acquire_write(self, frame, timeout=None):
        if self.writing is not None or self.finished:
            raise RuntimeError('Producer already owns a slot or has finished')
        sequence = self.write_sequence
        slot = sequence % 2
        self._wait(self.free[slot], timeout)
        if self.meta[slot*4+STATE] != FREE:
            self.stop()
            raise RuntimeError('Producer acquired a non-free slot')
        lease = StageLease(sequence, slot, sequence//2+1, int(frame))
        self.meta[slot*4:slot*4+4] = [WRITING, sequence, lease.generation, lease.frame]
        self.writing = lease
        return lease

    def _publish(self, lease, values):
        if self.writing != lease:
            raise RuntimeError('Producer does not own this lease')
        self._check(lease, WRITING)
        PACKET.pack_into(self.packets, lease.slot*PACKET.size, *values)
        self.meta[lease.slot*4+STATE] = READY
        self.write_sequence += 1
        self.writing = None
        self.ready[lease.slot].release()

    def publish(self, lease, sample, stamps, npu_forward_ms, npu_decode_ms):
        """stamps: wait_start, offer, copied, prepared, A_done, source_due or 0."""
        if sample['frame'] != lease.frame or len(stamps) != 6:
            raise ValueError('Frame/stamp mismatch')
        if not stamps[0] <= stamps[1] <= stamps[2] <= stamps[3] <= stamps[4]:
            raise ValueError('Nonmonotonic producer timestamps')
        self._publish(lease, (DATA, lease.sequence, lease.slot, lease.generation,
                             lease.frame, sample['pts'], *sample['time_base'], sample['time_s'],
                             *stamps, npu_forward_ms, npu_decode_ms))

    def finish(self, timeout=None):
        lease = self.acquire_write(-1, timeout)
        self._publish(lease, (END, lease.sequence, lease.slot, lease.generation, -1,
                             0, 1, 1, 0., 0, 0, 0, 0, 0, 0, 0., 0.))
        self.finished = True

    def claim(self):
        if self.reading is not None or self.ended:
            raise RuntimeError('Consumer already owns a slot or has ended')
        sequence = self.read_sequence
        slot = sequence % 2
        self._wait(self.ready[slot])
        values = PACKET.unpack_from(self.packets, slot*PACKET.size)
        kind, actual_sequence, actual_slot, generation, frame, pts, num, den, time_s, *rest = values
        lease = StageLease(sequence, slot, sequence//2+1, frame)
        self._check(lease, READY)
        if (actual_sequence, actual_slot, generation) != (sequence, slot, lease.generation) or kind not in (DATA, END):
            self.stop()
            raise RuntimeError('Corrupt or out-of-order mailbox packet')
        self.meta[slot*4+STATE] = READING
        self.reading = lease
        if kind == END:
            if frame != -1:
                self.stop()
                raise RuntimeError('Invalid end packet')
            self.release(lease)
            self.ended = True
            return None
        wait, offer, copied, prepared, done, due, forward_ms, decode_ms = rest
        sample = dict(frame=frame, pts=pts, time_base=[num, den], time_s=time_s)
        timing = dict(offer_ns=offer, a_done_ns=done, source_due_ns=due or None,
                      backpressure_ms=(offer-wait)/1e6, copy_ms=(copied-offer)/1e6,
                      prep_ms=(prepared-offer)/1e6, a_ms=(done-offer)/1e6,
                      npu_forward_ms=forward_ms, npu_decode_ms=decode_ms)
        return lease, sample, timing

    def release(self, lease):
        if self.reading != lease:
            raise RuntimeError('Consumer does not own this lease')
        self._check(lease, READING)
        self.meta[lease.slot*4+STATE] = FREE
        self.reading = None
        self.read_sequence += 1
        self.free[lease.slot].release()

    def stop(self):
        # Timed semaphore waits notice this within 100 ms; never fake a permit.
        self.stopped.set()
