"""Formal-frame observation counts. Caller owns serialization/locking."""
class TrackingCounts:
    def __init__(self):
        self.frames=self.selected=self.missing=self.lost_frames=self.loss_events=0
        self.missing_streak=self.max_missing_streak=0
        self._armed=False
    def add(self,pixel,state):
        self.frames+=1
        if pixel is not None:self.selected+=1;self.missing_streak=0
        else:
            self.missing+=1;self.missing_streak+=1
            self.max_missing_streak=max(self.max_missing_streak,self.missing_streak)
        if state in ('FINE','COARSE'):self._armed=True
        if state=='LOST':
            self.lost_frames+=1
            if self._armed:self.loss_events+=1;self._armed=False
    def snapshot(self):
        return dict(frames=self.frames,selected_frames=self.selected,missing_frames=self.missing,
                    selected_rate=self.selected/self.frames if self.frames else None,
                    lost_frames=self.lost_frames,loss_events=self.loss_events,
                    missing_streak=self.missing_streak,max_missing_streak=self.max_missing_streak)
