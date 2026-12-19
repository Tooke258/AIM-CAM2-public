"""Loopback-only AIMO device simulator; does not open a real camera or serial port."""
import math
import select
import socket
import threading
import time
import uuid
from bootstrap import ROOT
from glint_result_protocol import (HELLO, END, ACK, SYNC, SYNC_REPLY, SYNC_BODY,
    SYNC_REPLY_BODY, json_packet, envelope, recv_packet, observation, frame_packet)


class DemoDevice:
    def __init__(self, controller):
        self.controller=controller; self.stop=threading.Event(); self.clients=[]
        self.server=socket.socket(); self.server.bind(('127.0.0.1', 0)); self.server.listen(1); self.server.settimeout(.2)
        self.address=self.server.getsockname(); self.offset=3_000_000_000
        self.thread=threading.Thread(target=self._run, name='aim-demo-camera', daemon=True)
        self.angle_thread=threading.Thread(target=self._angles, name='aim-demo-angle', daemon=True)
        self._angle(); self.angle_thread.start(); self.thread.start()

    def _angle(self):
        self.controller.add(dict(pc_receive_ns=time.monotonic_ns(), angle_rad=-.037,
                                 enabled=True, feedback_ok=True, fault=0, source_epoch='demo-1'))

    def _angles(self):
        while not self.stop.wait(1/60):self._angle()

    def _run(self):
        while not self.stop.is_set():
            try:conn,_=self.server.accept()
            except socket.timeout:continue
            except OSError:break
            self.clients.append(conn)
            try:
                with conn:
                    conn.settimeout(.3); session=str(uuid.uuid4())
                    hello=dict(protocol='AIMO', version=1, mode_id=1, frame_wire_bytes=96, session_id=session,
                        clock=dict(clock_id='SIMULATED-CAM2-MONOTONIC'),
                        pixel=dict(image_size=[1920,1080], roi_xywh=[0,460,1920,260]),
                        transport=dict(max_age_ms=100), calibration_id='simulation-only')
                    conn.sendall(json_packet(HELLO, hello)); kind,_,_=recv_packet(conn)
                    if kind != ACK:raise ValueError('HELLO ACK missing')
                    i=0; begin=time.monotonic(); due=begin
                    while not self.stop.is_set():
                        now=time.monotonic()
                        if now >= due:
                            stamp=time.monotonic_ns()+self.offset
                            # A short missing interval exercises validity, without inventing predictions.
                            missing=90 <= i%150 < 94
                            row=dict(frame=i, pts=stamp-2_000_000, done_ns=stamp-500_000,
                                raw_glint_center=None if missing else [960+350*math.sin((now-begin)*1.2), 575],
                                current_association=not missing, state='LOST' if missing else 'FINE')
                            conn.sendall(frame_packet(session, observation(row), stamp, 0))
                            i+=1; due+=1/30
                            if now-due > .1:due=now+1/30
                        if select.select([conn],[],[],max(0., min(.01,due-time.monotonic())))[0]:
                            kind,body,received=recv_packet(conn)
                            if kind == SYNC:
                                t0,=SYNC_BODY.unpack(body)
                                conn.sendall(envelope(SYNC_REPLY, SYNC_REPLY_BODY.pack(t0, received+self.offset, time.monotonic_ns()+self.offset)))
                            elif kind != ACK:raise ValueError('Unexpected demo request')
            except (OSError, EOFError, ValueError):pass
            finally:self.clients.remove(conn)

    def close(self):
        self.stop.set(); self.server.close()
        for c in list(self.clients):
            try:c.shutdown(socket.SHUT_RDWR)
            except OSError:pass
        self.thread.join(2); self.angle_thread.join(2)
        if self.thread.is_alive() or self.angle_thread.is_alive():raise TimeoutError('Demo failed to stop')
