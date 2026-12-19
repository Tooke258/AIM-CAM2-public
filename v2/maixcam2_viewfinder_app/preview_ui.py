"""Small cached toolbar; camera pixels are composited separately at preview rate."""
import cv2,numpy as np
from preview_core import VIEW
BG=(17,25,37);FG=(232,240,248);GREEN=(100,235,173);DIM=(152,175,194)

def buttons():
    return [('exit','EXIT',(548,7,84,42)),('minus','-',(8,430,52,42)),
        ('plus','+',(68,430,52,42)),('full','FULL',(128,430,68,42)),
        ('fit','FIT',(204,430,68,42)),('box','BOX',(280,430,68,42)),
        ('light','LIGHT',(356,430,100,42)),('roi','ROI >',(464,430,76,42)),
        ('save','SAVE',(548,430,84,42))]

def hit(x,y):
    for action,_,(a,b,w,h) in buttons():
        if a<=x<a+w and b<=y<b+h:return action
    return None

def chrome(roi,zoom,fps,light,dirty,draw_mode,note=''):
    ui=np.full((480,640,3),BG,np.uint8)
    def text(value,x,y,color=FG,scale=.48):cv2.putText(ui,str(value),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    rate='%.1f'%fps if fps>0 else '--'
    text(note[:58] if note else 'AIM VIEWFINDER | '+rate+' preview Hz',10,22,GREEN,.5)
    text('ROI%s (%d,%d) %dx%d | %.2fx | %s'%('*' if dirty else '',*roi,zoom,'DRAW BOX' if draw_mode else 'PAN'),10,47,DIM,.43)
    for action,label,(x,y,w,h) in buttons():
        if action=='light':label='LAMP '+('ON' if light else 'OFF')
        cv2.rectangle(ui,(x,y),(x+w-1,y+h-1),(46,65,83),-1)
        active=(action=='box' and draw_mode) or (action=='light' and light) or (action=='save' and dirty)
        cv2.rectangle(ui,(x,y),(x+w-1,y+h-1),GREEN if active else DIM,1)
        text(label,x+8,y+27,GREEN if active else FG,.45)
    return ui

def overlay(canvas,viewport,roi,drag=None,window=None):
    vx,vy,vw,vh=VIEW;tile=canvas[vy:vy+vh,vx:vx+vw]
    def p(point):
        x,y=viewport.screen(point,window);return round(x-vx),round(y-vy)
    x,y,w,h=roi
    cv2.rectangle(tile,p((x,y)),p((x+w,y+h)),(100,235,173),2)
    if drag:cv2.rectangle(tile,p(drag[0]),p(drag[1]),(255,220,80),1)
    return canvas

def editor(settings,message='',editing=None):
    from glint_panel_view import render
    canvas,controls=render(640,480,'roi',settings,message=message,editing=editing)
    canvas[:68]=BG
    cv2.putText(canvas,'AIM VIEWFINDER',(18,32),cv2.FONT_HERSHEY_SIMPLEX,.78,GREEN,1,cv2.LINE_AA)
    cv2.putText(canvas,'Shared tracking ROI | full-image pixels',(18,57),cv2.FONT_HERSHEY_SIMPLEX,.49,DIM,1,cv2.LINE_AA)
    return canvas,controls
