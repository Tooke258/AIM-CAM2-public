"""Measure CAM2 mode changes using device monotonic frame-return times."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import statistics
import time

MODES = ((1920, 1080, 60), (3840, 2160, 30))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cycles", type=int, default=5)
    p.add_argument("--frames", type=int, default=72)
    p.add_argument("--methods", nargs="+", choices=("setters", "fps-after", "resolution-only", "reopen"),
                   default=("setters", "reopen"))
    a = p.parse_args()
    if a.cycles < 1 or a.frames < 24:
        p.error("Require at least one cycle and 24 frames per mode")

    from maix import camera, err, image

    clock = time.monotonic_ns
    fmt = image.Format.FMT_YVU420SP
    report = {"clock": "camera.read return, not exposure",
              "maixpy": importlib.metadata.version("MaixPy"),
              "sensor": camera.get_device_name(), "format": "NV21", "runs": []}

    def checkpoint():
        tmp = a.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(a.output)

    def open_mode(mode):
        return camera.Camera(width=mode[0], height=mode[1], format=fmt, fps=mode[2])

    def get_frame(cam):
        f = cam.read(block=True, block_ms=400)
        t = clock()
        if f is None:
            return t, None, False
        return t, [f.width(), f.height()], f.format() == fmt

    for method in a.methods:
        cam = None
        run = {"method": method, "switches": []}
        report["runs"].append(run)
        try:
            cam = open_mode(MODES[0])
            cam.skip_frames(15)
            last, size, ok = get_frame(cam)
            if size != list(MODES[0][:2]) or not ok:
                raise RuntimeError(f"Invalid initial frame: {size}, NV21={ok}")
            for i in range(2 * a.cycles):
                mode = MODES[(i + 1) % 2]
                row = {"from": MODES[i % 2], "to": mode, "reads": []}
                run["switches"].append(row)
                start = clock()
                if method != "reopen":
                    if method == "setters" and mode[2] == 30:
                        err.check_raise(cam.set_fps(mode[2]), "set_fps before upscale")
                    err.check_raise(cam.set_resolution(*mode[:2]), "set_resolution")
                    if method == "fps-after" or (method == "setters" and mode[2] == 60):
                        err.check_raise(cam.set_fps(mode[2]), "set_fps after resolution")
                else:
                    cam.close()
                    cam = None
                    cam = open_mode(mode)
                configured = clock()
                row["config_ms"] = (configured - start) / 1e6
                row["reported_fps"] = cam.fps()
                size_target = list(mode[:2])
                valid = []
                while len(row["reads"]) < a.frames:
                    now, size, fmt_ok = get_frame(cam)
                    row["reads"].append({"ms": (now - start) / 1e6,
                                         "size": size, "nv21": fmt_ok})
                    if size == size_target and fmt_ok:
                        if not valid:
                            row["first_target_ms"] = (now - start) / 1e6
                            row["gap_ms"] = (now - last) / 1e6
                        valid.append(now)
                    if now - start > 8e9:
                        break
                if len(valid) >= 24:
                    intervals = [(b - c) / 1e6 for c, b in zip(valid[8:], valid[9:])]
                    row["stable_hz"] = 1000 / statistics.mean(intervals)
                    row["interval_p95_ms"] = statistics.quantiles(intervals, n=100, method="inclusive")[94]
                row["valid_frames"] = len(valid)
                row["unexpected_frames"] = len(row["reads"]) - len(valid)
                print(json.dumps({k: v for k, v in row.items() if k != "reads"}), flush=True)
                checkpoint()
                if not valid:
                    raise RuntimeError("No valid target frames")
                last = valid[-1]
        except Exception as e:
            run["error"] = str(e)
            print(f"{method}: {e}", flush=True)
        finally:
            if cam is not None:
                cam.close()
            checkpoint()


if __name__ == "__main__":
    main()
