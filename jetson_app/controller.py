"""Read-only angle sources. The native serial owner can send ONLY status CR."""
from collections import deque
import json
import math
import os
import re
import threading
import time


class ControllerBuffer:
    def __init__(self, capacity=4096):
        self.lock = threading.Lock(); self.rows = deque(maxlen=capacity)
        self.epoch = 0; self.source_epoch = None; self.error = None
        self.accepted = self.rejected = 0

    def invalidate(self, error):
        with self.lock:
            self.rows.clear(); self.epoch += 1; self.error = str(error)[:240]

    def add(self, value, *, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        value = dict(value)
        try:
            t, q = value['pc_receive_ns'], value['angle_rad']
            if type(t) is not int or t < 0 or t > now+1_000_000:
                raise ValueError('Controller timestamp must be this Jetson monotonic clock')
            if type(q) not in (int, float) or not math.isfinite(q):
                raise ValueError('Finite angle_rad required')
            if any(type(value[k]) is not bool for k in ['enabled', 'feedback_ok']):
                raise ValueError('Explicit controller validity booleans required')
            if type(value['fault']) is not int or value['fault'] < 0:
                raise ValueError('Integer fault required')
        except (KeyError, TypeError, ValueError) as error:
            with self.lock:self.rejected += 1; self.error = str(error)
            return False
        with self.lock:
            epoch = value.get('source_epoch')
            if (epoch is not None and self.source_epoch is not None and epoch != self.source_epoch) or (self.rows and t < self.rows[-1]['pc_receive_ns']):
                self.rows.clear(); self.epoch += 1
            self.source_epoch = epoch
            self.rows.append(value); self.accepted += 1; self.error = None
            while self.rows and self.rows[0]['pc_receive_ns'] < now-5_000_000_000:self.rows.popleft()
        return True

    def snapshot(self):
        with self.lock:
            return list(self.rows), dict(epoch=self.epoch, error=self.error, accepted=self.accepted,
                                        rejected=self.rejected, retained=len(self.rows), capacity=self.rows.maxlen)


def parse_status(text, received_ns):
    def number(pattern):
        m = re.search(pattern, text, re.M)
        if not m:raise ValueError('Incomplete C-board status: '+pattern)
        return float(m.group(1))
    fault = re.search(r'fault=0x([0-9a-fA-F]+)', text)
    if not fault:raise ValueError('Missing motor fault')
    return dict(pc_receive_ns=received_ns,
        angle_rad=number(r'^\s*Angle\s*:\s*yaw:([-+0-9.eE]+)\s+rad'),
        enabled=bool(re.search(r'^\s*Enabled\s*:\s*Yes\s*$', text, re.M)),
        feedback_ok='feedback OK' in text and number(r'bus-off=([0-9]+)') == 0,
        fault=int(fault.group(1), 16), zero_set=bool(re.search(r'Beam zero\s*:\s*set', text)),
        source='cboard_status_read_only')


class PosixStatusPort:
    """No arbitrary command API, enable, motion, disable, config or zero writes."""
    def __init__(self, path):
        if os.name != 'posix':raise RuntimeError('Native serial input is Linux-only; use JSONL on PC')
        import array, fcntl, termios
        self.fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        self.exclusive = False
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.ioctl(self.fd, termios.TIOCEXCL)
            self.exclusive = True
            a = termios.tcgetattr(self.fd)
            a[0] = 0; a[1] = 0; a[3] = 0
            a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
            a[4] = a[5] = termios.B115200
            a[6][termios.VMIN] = 0; a[6][termios.VTIME] = 0
            termios.tcsetattr(self.fd, termios.TCSANOW, a)
            try:fcntl.ioctl(self.fd, termios.TIOCMBIC, array.array('i', [termios.TIOCM_DTR | termios.TIOCM_RTS]))
            except OSError as e:
                if e.errno not in (22, 25):raise
            termios.tcflush(self.fd, termios.TCIFLUSH)
        except BaseException:
            self.close(); raise

    def read_status(self, stop, timeout=.25):
        import select
        # The sole serial write in this package is this literal query.
        os.write(self.fd, b'status\r')
        data = bytearray(); deadline = time.monotonic()+timeout
        while time.monotonic() < deadline and not stop.is_set():
            if not select.select([self.fd], [], [], min(.02, max(0., deadline-time.monotonic())))[0]:continue
            chunk = os.read(self.fd, 4096)
            if not chunk:raise EOFError('Controller serial disconnected')
            data.extend(chunk)
            if len(data) > 16384:raise ValueError('Controller response exceeds 16 KiB')
            if re.search(rb'QGimbal:/\$\s*$', data):return parse_status(data.decode('utf-8', errors='replace'), time.monotonic_ns())
        raise TimeoutError('C-board status response timed out')

    def close(self):
        import fcntl, termios
        try:
            if self.exclusive:fcntl.ioctl(self.fd, termios.TIOCNXCL)
        finally:os.close(self.fd)


class SerialStatusSource:
    def __init__(self, buffer, path, hz=60.):
        if not 1 <= hz <= 100:raise ValueError('Status rate must be 1..100 Hz')
        self.buffer, self.path, self.hz = buffer, path, hz
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name='aim-controller-status', daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop.is_set():
            port = None
            try:
                port = PosixStatusPort(self.path)
                self.buffer.invalidate('Serial session opened; reference confirmation required')
                while not self.stop.is_set():
                    begin = time.monotonic()
                    value = port.read_status(self.stop)
                    if not value['zero_set']:raise ValueError('Controller horizontal/zero continuity unavailable')
                    self.buffer.add(value)
                    self.stop.wait(max(0., 1/self.hz-(time.monotonic()-begin)))
            except Exception as error:
                self.buffer.invalidate(error)
            finally:
                if port:port.close()
            self.stop.wait(1.)

    def close(self):
        self.stop.set(); self.thread.join(2.)
        if self.thread.is_alive():raise TimeoutError('Serial status owner did not stop')


class JsonlSource:
    """Existing tail reader, same-clock timestamps required; never opens serial."""
    def __init__(self, path):
        from rig_result_processor import ControllerSnapshotTail
        self.tail = ControllerSnapshotTail(path)
        self.lock = threading.Lock(); self.epoch = 0; self.identity = None
    def snapshot(self):
        rows, health = self.tail.snapshot()
        with self.lock:
            identity = (health['epoch'], rows[-1].get('source_epoch') if rows else None)
            if self.identity is not None and identity != self.identity:self.epoch += 1
            self.identity = identity
            # Never let a later reference confirmation pair a pre-reset sample.
            if rows:
                current=rows[-1].get('source_epoch');start=len(rows)-1
                while start>0 and rows[start-1].get('source_epoch')==current:start-=1
                rows=rows[start:]
            return rows, dict(health, epoch=self.epoch, retained=len(rows))
    def close(self):self.tail.close()
