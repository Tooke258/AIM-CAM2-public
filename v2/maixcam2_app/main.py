"""On-device tracking and frozen-frame diagnostics for MaixCAM2."""
import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
FULL = (1920, 1080)
ROI = (384, 216, 1152, 648)
TW, TH = 256, 192
MIN_R, MAX_R = 4, 36  # Pixel gates for this preview, not a physical diameter.
PREVIEW_HZ = 15


def contains(rect, x, y):
    a, b, w, h = rect
    return a <= x < a + w and b <= y < b + h


def search_tiles(size, origin, band):
    def axis(length, span, step, lo, hi):
        start = max(0, min(length - span, lo - 32)) & ~1
        end = max(start, min(length - span, hi + 32 - span)) & ~1
        return sorted(set(range(start, end, step)) | {end})
    ox, oy = origin
    x, y, w, h = band
    xs = axis(size[0], TW, 192, x-ox, x+w-ox)
    ys = axis(size[1], TH, 144, y-oy, y+h-oy)
    return [(x, y) for y in ys for x in xs]


def review(y, x, cy, radius):
    """Return a refined center and the deepest contour check that passed."""
    half = max(23, math.ceil(radius * 1.8 + 10))
    x0, y0 = max(0, round(x) - half), max(0, round(cy) - half)
    patch = y[y0:round(cy) + half + 1, x0:round(x) + half + 1]
    stages = ("NO EDGE", "EDGE SIZE", "CENTER OFFSET", "NOT ROUND")
    stage, best = 0, None
    if min(patch.shape) < 12:
        return None, "EDGE CLIPPED"
    edges = cv2.Canny(cv2.GaussianBlur(patch, (3, 3), .65), 22, 54)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if len(contour) < 18 or area < 20:
            continue
        stage = max(stage, 1)
        (px, py), r = cv2.minEnclosingCircle(contour)
        if not max(MIN_R, radius * .62) <= r <= min(MAX_R, radius * 1.55):
            continue
        stage = max(stage, 2)
        dist = math.hypot(px + x0 - x, py + y0 - cy)
        if dist > max(8, radius * .85):
            continue
        stage = max(stage, 3)
        points = contour[:, 0, :].astype(np.float32)
        q = points - np.array([px, py], np.float32)
        circularity = area / (math.pi * r * r)
        if circularity < .64 or np.mean(np.abs(np.hypot(q[:, 0], q[:, 1]) - r) <= max(1.4, .15 * r)) < .76:
            continue
        design = np.column_stack((2 * q, np.ones(len(q), np.float32)))
        dx, dy, k = np.linalg.lstsq(design, (q*q).sum(axis=1), rcond=None)[0]
        fitted = math.sqrt(max(0., float(k + dx*dx + dy*dy)))
        if math.hypot(dx, dy) <= 2 and MIN_R <= fitted <= MAX_R:
            px, py, r = px + float(dx), py + float(dy), fitted
        score = circularity - .02 * dist
        if best is None or score > best[0]:
            best = score, (px+x0, py+y0, r)
    return (best[1], "PASS") if best else (None, stages[stage])


def unique(rows):
    """Merge overlapping tile detections, preferring an intact box to a clipped one."""
    ranked = sorted(rows, key=lambda r: (r["reason"] == "TILE EDGE", -r["score"]))
    result = []
    for row in ranked:
        x, y, w, h = row["box"]
        def same(old):
            a, b, c, d = old["box"]
            overlap = max(0, min(x+w,a+c)-max(x,a))*max(0,min(y+h,b+d)-max(y,b))
            return overlap >= .45*min(w*h,c*d)
        if not any(same(old) for old in result):
            result.append(row)
    return sorted(result, key=lambda r: -r["score"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int)
    p.add_argument("--headless", action="store_true")
    p.add_argument("--mode", choices=("setup", "diag", "track"), default="setup")
    p.add_argument("--output", type=Path, help="Save one completed diagnostic capture")
    a = p.parse_args([arg for arg in sys.argv[1:] if arg.strip()])
    if a.frames is not None and a.frames < 1:
        p.error("--frames must be positive")
    from maix import app, camera, display, err, image, nn, touchscreen

    cv2.setNumThreads(1)
    det = nn.YOLO11(str(ROOT/"models"/"steel_ball.mud"), dual_buff=False)
    screen = None if a.headless else display.Display()
    touch = None if a.headless else touchscreen.TouchScreen()
    rgb_fmt = image.Format.FMT_RGB888
    state_dir = Path("/maixapp/share/aim_steel_ball")
    config = state_dir/"band.json"
    band = ROI
    try:
        x,y,w,h = (int(v) for v in json.loads(config.read_text()))
        if 0 <= x <= FULL[0]-w and 0 <= y <= FULL[1]-h and w >= 16 and h >= 16:
            band = (x,y,w,h)
    except (OSError, ValueError, TypeError):
        pass

    cam = camera.Camera(*FULL, image.Format.FMT_YVU420SP, fps=60)
    mode = a.mode
    origin, size = (0, 0), FULL
    tiles = []
    idx = lost = 0
    current = previous = pending = frozen = frozen_ns = sweep_start = None
    all_rows, results, anchor = [], [], None
    display_map = None
    last_draw, down = 0., False
    samples, gaps = [], deque(maxlen=60)
    last_read, note = None, ""
    reads, failures, measured = 0, 0, 0

    def reset():
        nonlocal idx, lost, current, previous, pending, frozen, frozen_ns, sweep_start, all_rows, results
        idx = lost = 0
        current = previous = pending = frozen = frozen_ns = sweep_start = None
        all_rows, results = [], []

    def configure(target):
        nonlocal mode, origin, size, tiles, note, anchor, display_map, last_read
        mode, anchor, display_map, note = target, None, None, ""
        reset()
        use_roi = mode == "track" and contains(ROI, *band[:2]) and contains(ROI, band[0]+band[2]-1, band[1]+band[3]-1)
        x, y, w, h = ROI if use_roi else (0, 0, *FULL)
        if size != (w,h):
            err.check_raise(cam.set_resolution(w,h))
            err.check_raise(cam.set_windowing([x,y,w,h]))
        origin, size = (x,y), (w,h)
        tiles = search_tiles(size,origin,band)
        last_read = None
        gaps.clear()

    def grab():
        nonlocal last_read, reads, failures
        frame = cam.read(block=True, block_ms=300)
        now = time.monotonic_ns()
        if frame is None or (frame.width(), frame.height()) != size:
            failures += 1
            return None, now
        if last_read is not None:
            gaps.append((now-last_read)/1e9)
        last_read = now
        reads += 1
        return frame, now

    def raw_view(frame):
        raw = np.frombuffer(frame.to_bytes(copy=False), np.uint8)
        w,h = size
        if raw.size != w*h*3//2:
            raise RuntimeError("Unexpected NV21 buffer size")
        return raw.reshape(h*3//2,w)

    def detect(raw, tx, ty, diagnostic):
        h = size[1]
        crop = np.empty((TH*3//2,TW),np.uint8)
        crop[:TH] = raw[ty:ty+TH,tx:tx+TW]
        crop[TH:] = raw[h+ty//2:h+(ty+TH)//2,tx:tx+TW]
        rgb = cv2.cvtColor(crop,cv2.COLOR_YUV2RGB_NV21)
        padded = np.full((320,320,3),114,np.uint8)
        padded[40:280] = cv2.resize(rgb,(320,240))
        found = det.detect(image.from_bytes(320,320,rgb_fmt,padded.tobytes()),
                           conf_th=.10 if diagnostic else .20,iou_th=.70)
        rows = []
        for obj in sorted(found,key=lambda o:-o.score)[:12]:
            if obj.class_id != 0 or min(obj.w,obj.h) <= 0:
                continue
            lx, ly = tx+obj.x/1.25, ty+(obj.y-40)/1.25
            w,h = obj.w/1.25,obj.h/1.25
            x,y,r = lx+w/2,ly+h/2,(w+h)/4
            ox,oy = origin
            center = None
            if lx <= tx+1 or ly <= ty+1 or lx+w >= tx+TW-1 or ly+h >= ty+TH-1:
                reason = "TILE EDGE"
            elif not contains(band,x+ox,y+oy):
                reason = "OUTSIDE BAND"
            elif obj.score < .20:
                reason = "LOW SCORE"
            elif not MIN_R <= r <= MAX_R:
                reason = "BOX SIZE"
            else:
                center,reason = review(raw[:size[1]],x,y,r)
                if center and not contains(band,center[0]+ox,center[1]+oy):
                    center,reason = None,"OUTSIDE BAND"
            rows.append(dict(box=[lx+ox,ly+oy,w,h],diameter_px=2*r,score=float(obj.score),
                             reason=reason,tile_origin=[tx+ox,ty+oy],center=[center[0]+ox,center[1]+oy,center[2]] if center else None))
        return rows

    def save_capture(dest):
        dest.mkdir(parents=True,exist_ok=True)
        stem = "diag-"+str(time.time_ns())
        (dest/(stem+".nv21")).write_bytes(frozen.tobytes())
        (dest/(stem+".json")).write_text(json.dumps(
            dict(width=size[0],height=size[1],format="NV21",origin=origin,band=band,
                 frame_return_monotonic_ns=frozen_ns,tiles=tiles,diagnostic_conf=.10,
                 acceptance_conf=.20,completed_tiles=idx,tiles_total=len(tiles),
                 detections=all_rows,candidates=results),indent=2)+"\n")
        return stem

    def draw(raw, elapsed):
        nonlocal display_map
        w,h = screen.width(),screen.height()
        header, footer = 57, (126 if mode=="diag" else 34)
        scale = min(w/size[0],(h-header-footer)/size[1])
        rw,rh = round(size[0]*scale),round(size[1]*scale)
        px,py = (w-rw)//2,header+(h-header-footer-rh)//2
        display_map = (px,py,rw,rh,scale,origin)
        gray = np.full((h,w),18,np.uint8)
        gray[py:py+rh,px:px+rw] = cv2.resize(raw[:size[1]],(rw,rh),interpolation=cv2.INTER_AREA)
        ui = cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        def point(x,y):
            return round(px+(x-origin[0])*scale),round(py+(y-origin[1])*scale)
        def label(msg,x,y,color=(235,241,245),s=.48):
            cv2.putText(ui,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,s,color,1,cv2.LINE_AA)
        actions = ("VIEW","DIAG","TRACK","SCAN","SAVE","EXIT")
        for i,name in enumerate(actions):
            l,r = i*w//6,(i+1)*w//6
            active = (mode,name) in (("setup","VIEW"),("diag","DIAG"),("track","TRACK"))
            enabled = name != "SAVE" or (mode=="diag" and frozen is not None and idx==len(tiles))
            cv2.rectangle(ui,(l+2,2),(r-2,33),(51,97,102) if active else ((43,51,63) if enabled else (30,34,40)),-1)
            label(name,l+6,23,s=.46)
        fps = len(gaps)/sum(gaps) if gaps and sum(gaps)>0 else 0
        status = f"{fps:.1f} FPS   {elapsed:.1f} ms"
        if mode=="diag":
            status = f"FROZEN  {idx}/{len(tiles)} tiles   {len(results)} candidates"
        elif mode=="track" and current and not lost:
            status += f"   LOCK {current[0]+origin[0]:.1f}, {current[1]+origin[1]:.1f}"
        elif mode=="track":
            status += "   NO MEASUREMENT" if current else "   SEARCH"
        else:
            status += "   FULL VIEW"
        label(status,7,51)
        bx,by,bw,bh = band
        cv2.rectangle(ui,point(bx,by),point(bx+bw-1,by+bh-1),(70,205,240),1)
        if anchor:
            cv2.drawMarker(ui,point(*anchor),(70,205,240),cv2.MARKER_CROSS,12,1)
        shown = results[:5] if mode=="diag" else results[:1] if mode=="track" and not current else []
        for i,row in enumerate(shown,1):
            x,y,bw,bh = row["box"]
            color = (90,240,163) if row["center"] else (242,156,109)
            cv2.rectangle(ui,point(x,y),point(x+bw,y+bh),color,1)
            u,v=point(x,y)
            label(str(i),u,max(py+11,v-3),color,.4)
            if row["center"]:
                cx,cy,r = row["center"]
                cv2.drawMarker(ui,point(cx,cy),color,cv2.MARKER_CROSS,9,1)
            if mode=="diag":
                label(f'{i}  p={row["score"]:.2f}  d={row["diameter_px"]:.1f}px  {row["reason"]}',
                      8,h-footer+16+(i-1)*17,color,.43)
        if current and not lost:
            x,y,r,_=current
            xy=point(x+origin[0],y+origin[1])
            cv2.circle(ui,xy,max(2,round(r*scale)),(70,233,160),1)
            cv2.drawMarker(ui,xy,(255,226,79),cv2.MARKER_CROSS,12,1)
        hint = {"setup":"Tap two opposite corners to set the search band.",
                "diag":"SCAN captures a new frame. SAVE exports all candidates.",
                "track":"SCAN resets lock. DIAG inspects a separate frame."}[mode]
        label(note or hint,7,h-9,(164,205,219),.39)
        screen.show(image.from_bytes(w,h,rgb_fmt,ui.tobytes()))

    def handle_touch():
        nonlocal down, anchor, band, tiles, note
        x,y,pressed = touch.read()
        fresh,down = pressed and not down,pressed
        if not fresh:
            return False
        if y<35:
            action = min(5,max(0, x*6//screen.width()))
            if action==5:
                return True
            if action<3:
                configure(("setup","diag","track")[action])
            elif action==3:
                reset()
                note=""
            elif mode=="diag" and frozen is not None and idx==len(tiles):
                try:
                    save_capture(state_dir/"captures")
                    note="Saved NV21 + JSON to shared storage"
                except OSError as e:
                    note="Save failed"
                    print(e,flush=True)
        elif mode=="setup" and display_map:
            px,py,rw,rh,scale,(ox,oy) = display_map
            if contains((px,py,rw,rh),x,y):
                here = min(FULL[0]-1,ox+int((x-px)/scale)),min(FULL[1]-1,oy+int((y-py)/scale))
                if anchor is None:
                    anchor = here
                    note = "Tap the opposite corner."
                else:
                    left,right = sorted((here[0],anchor[0]))
                    top,bottom = sorted((here[1],anchor[1]))
                    if right-left >= 16 and bottom-top >= 16:
                        band = left,top,right-left+1,bottom-top+1
                        state_dir.mkdir(parents=True,exist_ok=True)
                        tmp = config.with_suffix(".tmp")
                        tmp.write_text(json.dumps(band)+"\n")
                        tmp.replace(config)
                        note = "Search band saved."
                    else:
                        note = "Band too small; tap two new corners."
                    anchor=None
        return False

    try:
        configure(mode)
        while not app.need_exit() and (a.frames is None or len(samples)<a.frames):
            if screen and handle_touch():
                break
            now = time.monotonic()
            start = time.monotonic()
            if mode=="diag" and frozen is not None:
                raw = frozen
            else:
                frame,t = grab()
                if frame is None:
                    continue
                if mode=="setup" and screen and now-last_draw < 1/PREVIEW_HZ:
                    continue
                raw=raw_view(frame)
                del frame
                start = t/1e9
                if mode=="diag":
                    frozen, frozen_ns, sweep_start = raw,t,time.monotonic()
            if mode=="diag":
                if idx<len(tiles):
                    all_rows.extend(detect(raw,*tiles[idx],True))
                    idx+=1
                    results=unique(all_rows)
                    if idx==len(tiles):
                        print("DIAG_DONE",json.dumps(dict(tiles=idx,raw=len(all_rows),candidates=len(results),
                              reasons=Counter(r["reason"] for r in results),sweep_ms=1000*(time.monotonic()-sweep_start))),flush=True)
                        if a.output:
                            save_capture(a.output)
                elif a.headless:
                    break
                else:
                    time.sleep(.016)
            elif mode=="track":
                y = raw[:size[1]]
                if current:
                    x,cy,r,t0=current
                    if previous and t0>previous[3] and t-t0<100_000_000:
                        dt=min(2.,(t-t0)/(t0-previous[3]))
                        x+=float(np.clip((x-previous[0])*dt,-18,18))
                        cy+=float(np.clip((cy-previous[1])*dt,-18,18))
                    center,_=review(y,x,cy,r)
                    if center and contains(band,center[0]+origin[0],center[1]+origin[1]):
                        previous,current,lost=current,(*center,t),0
                    else:
                        lost+=1
                        if lost>=3:
                            current=previous=pending=None
                elif pending:
                    center,_=review(y,*pending)
                    if center and contains(band,center[0]+origin[0],center[1]+origin[1]):
                        current,lost=(*center,t),0
                    pending=None
                else:
                    results=detect(raw,*tiles[idx],False)
                    idx=(idx+1)%len(tiles)
                    accepted=next((r["center"] for r in results if r["center"]),None)
                    if accepted:
                        pending=(accepted[0]-origin[0],accepted[1]-origin[1],accepted[2])
                measured+=bool(current and not lost)
            elapsed=(time.monotonic()-start)*1000
            if screen and now-last_draw>=1/PREVIEW_HZ:
                draw(raw,elapsed)
                last_draw=now
            if a.frames:
                samples.append(elapsed)
    finally:
        cam.close()
    if a.frames or a.headless:
        print("APP_SMOKE",json.dumps(dict(mode=mode,reads=reads,invalid_reads=failures,measurements=measured,
              processing_p95_ms=float(np.percentile(samples,95)) if samples else None)),flush=True)


if __name__=="__main__":
    main()
