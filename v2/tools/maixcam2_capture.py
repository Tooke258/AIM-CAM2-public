"""Run on MaixCAM2 with MaixPy; probe read cadence or save lossless stills."""
import argparse
import csv
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import platform
import statistics
import time


MODES={"1080p": (1920, 1080, 60), "4k": (3840, 2160, 30)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("probe", "stills"))
    p.add_argument("--mode", choices=MODES, default="1080p")
    p.add_argument("--fps", type=int, help="Override the mode's nominal frame rate")
    p.add_argument("--count", type=int)
    p.add_argument("--interval", type=float, default=2.0, help="Seconds between stills")
    p.add_argument("--warmup-frames", type=int, default=15, help="Frames to discard after opening; not an AE convergence guarantee")
    p.add_argument("--exposure-us", type=int)
    p.add_argument("--gain", type=int, help="MaixPy camera gain units")
    p.add_argument("--lock-auto-exposure",action="store_true",help="After warmup, lock current AE exposure and gain")
    p.add_argument("--format", choices=("nv21", "rgb"), default="nv21",
                   help="Camera output format; NV21 supports 4K")
    p.add_argument("--output", type=Path, default=Path("/root/aim_cam2"))
    a = p.parse_args()
    if a.interval < 0 or a.warmup_frames < 0 or (a.count is not None and a.count < 1) or (a.fps is not None and a.fps < 1):
        p.error("Invalid count, frame rate, or interval")
    if (a.exposure_us is None) != (a.gain is None) or (
        a.exposure_us is not None and (a.exposure_us <= 0 or a.gain <= 0)
    ):
        p.error("Manual mode requires both positive --exposure-us and --gain")
    if a.lock_auto_exposure and a.exposure_us is not None:
        p.error("Choose explicit manual settings or lock-auto-exposure")
    from maix import app, camera, err, image

    width, height, fps = MODES[a.mode]
    fps = a.fps if a.fps is not None else fps
    count = a.count if a.count is not None else (240 if a.action == "probe" else 20)
    out = a.output / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + a.mode + "_" + a.action)
    out.mkdir(parents=True)
    fmt = image.Format.FMT_YVU420SP if a.format == "nv21" else image.Format.FMT_RGB888
    cam = camera.Camera(width=width, height=height, format=fmt, fps=fps)
    meta = dict(mode=a.mode, requested_size=[width, height], requested_fps=fps,
                action=a.action, camera_format=a.format, clock="device monotonic, camera.read return; not exposure",
                platform=platform.platform(), sensor=camera.get_device_name(),warmup_frames=a.warmup_frames,
                lock_auto_exposure=a.lock_auto_exposure,
                requested_exposure_us=a.exposure_us,requested_gain=a.gain)
    try:
        meta["maixpy_version"] = importlib.metadata.version("MaixPy")
    except importlib.metadata.PackageNotFoundError:
        meta["maixpy_version"] = None
    rows = []
    try:
        if a.warmup_frames:
            cam.skip_frames(a.warmup_frames)
        # ISP startup can overwrite settings issued immediately after Camera().
        # Apply explicit settings after startup, then check the actual readback.
        if a.exposure_us is not None:
            cam.exp_mode(camera.AeMode.Manual)
            cam.exposure(a.exposure_us)
            cam.gain(a.gain)
            cam.skip_frames(8)
            if cam.exp_mode()!=camera.AeMode.Manual or abs(cam.exposure()-a.exposure_us)>max(100,a.exposure_us*.01) or abs(cam.gain()-a.gain)>max(1,a.gain*.02):
                raise RuntimeError('Manual exposure/gain readback differs from requested settings')
        if a.lock_auto_exposure:
            exposure,gain=cam.exposure(),cam.gain()
            cam.exp_mode(camera.AeMode.Manual)
            cam.exposure(exposure)
            cam.gain(gain)
            cam.skip_frames(8)
            if cam.exp_mode()!=camera.AeMode.Manual:
                raise RuntimeError('Camera failed to enter manual exposure mode')
        cam.clear_buff()
        meta.update(camera_reported_fps=cam.fps(), exposure_us=cam.exposure(), gain=cam.gain(),
                    exposure_mode=str(cam.exp_mode()), white_balance_mode=str(cam.awb_mode()))
        first_shape = None
        last_saved = None
        read_count = 0
        while len(rows) < count and not app.need_exit():
            before = time.monotonic_ns()
            frame = cam.read(block=True, block_ms=1000)
            after = time.monotonic_ns()
            if frame is None:
                raise RuntimeError("Camera read timed out")
            size = [frame.width(), frame.height()]
            if first_shape is None:
                first_shape = size
                meta["delivered_size"] = size
                print(json.dumps(meta, ensure_ascii=False), flush=True)
            elif first_shape != size:
                raise RuntimeError(f"Camera frame size changed from {first_shape} to {size}")
            read_count += 1
            file_name = ""
            if a.action == "stills":
                if last_saved is not None and after - last_saved < a.interval * 1e9:
                    continue
                suffix = "nv21" if a.format == "nv21" else "png"
                file_name = f"frame_{len(rows):04d}.{suffix}"
                if suffix == "nv21":
                    data = bytes(frame.to_bytes())
                    expected = size[0] * size[1] * 3 // 2
                    if len(data) != expected:
                        raise RuntimeError(f"Expected packed NV21 ({expected} bytes), got {len(data)}")
                    (out / file_name).write_bytes(data)
                else:
                    err.check_raise(frame.save(str(out / file_name)), f"Failed to save {file_name}")
                last_saved = after
                print(f"Saved {file_name}", flush=True)
            rows.append((read_count, after, after - before, file_name,
                         cam.exposure() if a.action=='stills' else '',cam.gain() if a.action=='stills' else ''))
        meta["completed"] = len(rows) == count
    finally:
        cam.close()
        with (out / "frames.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(("read_index", "read_return_monotonic_ns", "read_call_duration_ns", "image",
                        "exposure_setting_us_after_read", "gain_setting_after_read"))
            w.writerows(rows)
        if a.action == "probe" and len(rows) >= 3:
            delta = [(b[1] - c[1]) / 1e6 for c, b in zip(rows, rows[1:])]
            meta.update(read_rate_hz=1000 / statistics.mean(delta),
                        interval_median_ms=statistics.median(delta),
                        interval_p95_ms=statistics.quantiles(delta, n=100, method="inclusive")[94])
        meta["recorded"] = len(rows)
        (out / "capture.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{out}\n{json.dumps(meta, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
