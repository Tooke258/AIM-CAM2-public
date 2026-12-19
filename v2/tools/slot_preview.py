"""Sampled previews with an owned snapshot before a shared slot is released."""
import time
import zlib
import cv2
import numpy as np
from roi_geometry import fit_rect


def diagnostic_crc(frame, enabled):
    return zlib.crc32(frame) if enabled else None


class SlotPreview:
    def __init__(self, shape, hz, after_release=False, deferred=False, spool=None):
        self.spool=spool;self.sample_count=0
        self.stream_bound_bytes=(spool.queue.maxsize+2)*int(np.prod(spool.shape)) if spool is not None else 0
        self.hz = hz
        self.deferred = deferred
        self.after_release = after_release or deferred or spool is not None
        self.owned = np.empty(shape, np.uint8) if self.after_release and not deferred and hz > 0 else None
        self.last_pts = None
        self.previews = []
        self.meta = []
        self.pending = []
        self.pending_bytes = 0

    @property
    def retained_bytes(self):
        if self.spool is not None:return self.stream_bound_bytes
        return self.pending_bytes + len(self.previews)*650*130*3

    @staticmethod
    def render(frame, frontend):
        bgr = frontend.crop(frame, 0, 0, frame.shape[1],frame.shape[0]*2//3) if frontend else frame
        h,w=bgr.shape[:2];x,y,rw,rh=fit_rect(w,h,650,130)
        canvas=np.zeros((130,650,3),np.uint8)
        canvas[y:y+rh,x:x+rw]=cv2.resize(bgr,(rw,rh))
        return canvas.tobytes()

    def materialize(self, frontend):
        """Only called after capture timing has stopped; source order is preserved."""
        if self.spool is not None:
            return dict(streaming=True,frames=self.sample_count,writer=self.spool.close())
        begin = time.monotonic_ns()
        count, raw_bytes = len(self.pending), self.pending_bytes
        for i, frame in enumerate(self.pending):
            self.previews.append(self.render(frame, frontend))
            self.pending_bytes -= frame.nbytes
            self.pending[i] = None
        self.pending.clear()
        if self.pending_bytes or len(self.previews) != len(self.meta):
            raise RuntimeError('Deferred preview accounting mismatch')
        return dict(deferred=self.deferred, frames=count, raw_bytes=raw_bytes,
                    finalize_ms=(time.monotonic_ns()-begin)/1e6)

    def complete(self, frame, sample, frontend, release,force=False):
        begin = time.monotonic_ns()
        due = force or (self.hz > 0 and (self.last_pts is None or sample['pts']-self.last_pts >= 1e9/self.hz))
        snapshot_ms = 0.
        released_ns = None
        if self.after_release:
            if due:
                # Never let conversion or resize borrow a released producer slot.
                if self.deferred or self.spool is not None:
                    frame = frame.copy()
                else:
                    np.copyto(self.owned, frame)
                    frame = self.owned
            snapshot_ms = (time.monotonic_ns()-begin)/1e6
            release()
            released_ns = time.monotonic_ns()
        render_begin = time.monotonic_ns()
        if due:
            if self.spool is not None:
                self.spool.submit((dict(frame=sample['frame'],source_ns=sample['pts'],preview_index=self.sample_count,trigger='identity_event' if force else 'periodic'),frame))
                self.sample_count+=1
            elif self.deferred:
                self.pending.append(frame)
                self.pending_bytes += frame.nbytes
            else:
                self.previews.append(self.render(frame, frontend))
            if self.spool is None:self.meta.append(dict(frame=sample['frame'], source_ns=sample['pts'], preview_index=len(self.meta)))
            self.last_pts = sample['pts']
        rendered_ns = time.monotonic_ns()
        if not self.after_release:
            release()
            released_ns = time.monotonic_ns()
        return dict(preview_copy_ms=snapshot_ms+(rendered_ns-render_begin)/1e6,
                    preview_forced=force,
                    preview_snapshot_ms=snapshot_ms, preview_render_ms=0. if self.deferred else (rendered_ns-render_begin)/1e6,
                    slot_release_ns=released_ns, preview_sampled=due)
