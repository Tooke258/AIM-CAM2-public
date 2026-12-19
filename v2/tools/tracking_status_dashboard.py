"""Whole-sequence status, center traces and current diagnostic crop in every frame."""
import cv2
import numpy as np

COLORS=dict(FINE=(100,220,100),COARSE=(40,195,255),ACQUIRING=(220,160,90),COAST=(215,100,210),LOST=(70,70,235))


def longest_false_run(mask):
    longest=run=0
    for value in mask:
        run=0 if value else run+1;longest=max(longest,run)
    return longest


class StatusDashboard:
    def __init__(self,base,rows):
        self.base=base;self.rows=rows;self.n=len(rows)
        self.canvas=np.full((1080,1920,3),(27,23,19),np.uint8)
        self.timeline=(220,1880);self.times=np.asarray([r['time_s'] for r in rows])
        self.xs=np.rint(220+(self.times-self.times[0])/max(self.times[-1]-self.times[0],1e-9)*1660).astype(int)
        self.text(self.canvas,'Whole-clip status | green FINE | amber COARSE | purple PREDICTION ONLY | red LOST',24,655,.66)
        bars=[('Reference fine',695,[r['center'] is not None for r in base]),('Trial fine',733,[r['center'] is not None for r in rows]),('Target identity',771,[r['lock']['target_locked'] for r in rows])]
        for label,y,mask in bars:
            self.text(self.canvas,label,24,y+22,.6)
            for i,value in enumerate(mask):
                end=self.xs[i+1] if i+1<self.n else 1880
                color=(100,220,100) if value else (65,65,170)
                if label=='Target identity':color=COLORS[rows[i]['lock']['state']]
                cv2.rectangle(self.canvas,(self.xs[i],y),(max(self.xs[i],end),y+26),color,-1)
        for dim,label,y0,y1 in [(0,'center X / px',825,900),(1,'center Y / px',930,1005)]:
            values=[c[dim] for r in rows for c in [r['lock']['coarse_center'],r['center']] if c is not None]
            lo,hi=(min(values),max(values)) if values else (0.,1.)
            padding=max(5.,.1*(hi-lo));lo-=padding;hi+=padding
            self.text(self.canvas,label,24,y0+20,.55)
            self.text(self.canvas,f'{lo:.1f}..{hi:.1f}',24,y0+45,.45)
            cv2.rectangle(self.canvas,(220,y0),(1880,y1),(70,70,70),1)
            for name,color in [('coarse',(40,195,255)),('fine',(100,220,100))]:
                for i,row in enumerate(rows):
                    center=row['lock']['coarse_center'] if name=='coarse' else row['center']
                    if center is not None:
                        y=round(y1-(center[dim]-lo)/(hi-lo)*(y1-y0))
                        cv2.circle(self.canvas,(self.xs[i],y),1,color,-1)
        for t in np.linspace(self.times[0],self.times[-1],7):
            x=round(220+(t-self.times[0])/max(self.times[-1]-self.times[0],1e-9)*1660)
            self.text(self.canvas,f'{t:.1f}s',x-20,1030,.45)
        self.text(self.canvas,'Coarse center is detector precision. Fine ellipse is a current-image candidate. Physical angle remains unqualified.',24,1063,.61)

    @staticmethod
    def text(canvas,value,x,y,size=.6,color=(235,235,235)):
        cv2.putText(canvas,value,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)

    def render(self,image,i):
        row=self.rows[i];old=self.base[i];lock=row['lock'];canvas=self.canvas.copy()
        state=lock['state'];color=COLORS[state]
        self.text(canvas,f'Tracking recovery | F{i:04d}/{self.n-1} | source {row["time_s"]:.3f}s | {state}',24,35,.88,color)
        marked=image.copy();coarse=row.get('chosen_coarse');center=lock['coarse_center'] or row['center'] or lock['predicted_center']
        if coarse:
            x0,y0,x1,y1=coarse['box'];cv2.rectangle(marked,(round(x0),round(y0)),(round(x1),round(y1)),(40,195,255),2)
        for e,col in [(old.get('ellipse'),(210,140,90)),(row.get('ellipse'),(100,220,100))]:
            if e:cv2.ellipse(marked,(tuple(e['center']),tuple(e['diameters']),e['angle_deg']),col,2,cv2.LINE_AA)
        if row['center'] is not None:cv2.drawMarker(marked,tuple(map(round,row['center'])),(100,220,100),cv2.MARKER_CROSS,16,2)
        if lock['predicted_center'] is not None:
            cv2.drawMarker(marked,tuple(map(round,lock['predicted_center'])),COLORS['COAST'],cv2.MARKER_TILTED_CROSS,22,2)
        canvas[70:610,0:960]=cv2.resize(marked,(960,540))
        if center is not None:
            cx,cy=np.clip(np.rint(center).astype(int),[110,110],np.array(image.shape[1::-1])-111)
            canvas[90:530,980:1420]=cv2.resize(marked[cy-110:cy+110,cx-110:cx+110],(440,440))
        values=[f'Current status: {state}',f'Detector candidates: {row["raw_coarse_count"]} -> {row["kept_coarse_count"]}',
            f'Reference fine: {int(old["center"] is not None)}',f'Trial fine: {int(row["center"] is not None)}',
            f'Current target observed: {int(lock["current_target_observed"])}',f'Fine missing run: {row["fine_missing_run"]} frames',
            f'Target missing run: {row["target_missing_run"]} frames',f'Recovery: {row["recovery_reason"]}',
            'Fine reason:']
        for j,value in enumerate(values):self.text(canvas,value,1440,105+j*35,.48,color if j==0 else (235,235,235))
        reason=row['reason']
        for j in range(0,len(reason),43):self.text(canvas,reason[j:j+43],1440,425+(j//43)*24,.43)
        self.text(canvas,'Blue: reference ellipse | Green: trial fine | Amber: detector box',980,565,.52)
        self.text(canvas,'Purple X is predicted only; no precise measurement or angle.',980,598,.52)
        x=self.xs[i];cv2.line(canvas,(x,685),(x,1010),(250,250,250),2)
        return canvas
