"""Measure CAM2 camera.read cadence in native 1080p60 and a fixed hardware ROI."""
import argparse
import json
import statistics
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seconds", type=float, default=30)
    p.add_argument("--model", type=Path)
    p.add_argument("--tile", type=Path, help="Preloaded RGB test tile; isolates concurrent inference load")
    a = p.parse_args()
    if a.seconds <= 0 or bool(a.model) != bool(a.tile):
        p.error("Use a positive duration and supply both model and tile, or neither")

    from maix import camera, err, image, nn

    def counters():
        proc = Path("/proc/ax_proc")
        data = {}
        for name in ("vin/statistics", "ivps"):
            try:
                data[name] = (proc / name).read_text()
            except OSError:
                pass
        return data

    def stats(samples):
        values = [(v - u) / 1e6 for u, v in zip(samples, samples[1:])]
        if not values:
            return {}
        q = statistics.quantiles(values, n=100, method="inclusive") if len(values) > 1 else values * 99
        return dict(fps=1000 / statistics.mean(values), p50_ms=statistics.median(values),
                    p95_ms=q[94], p99_ms=q[98], max_ms=max(values),
                    gaps_over_25_ms=sum(v > 25 for v in values),
                    gaps_at_least_33_33_ms=sum(v >= 1000 / 30 for v in values))

    cam = camera.Camera(width=1920, height=1080, fps=60, format=image.Format.FMT_YVU420SP)
    report = {"clock": "monotonic time at camera.read return; not exposure",
              "roi": [384, 216, 1152, 648], "cases": {}}
    try:
        for case in ("full", "roi", "roi_with_yolo"):
            if case == "full":
                expected = (1920, 1080)
                err.check_raise(cam.set_windowing([0, 0, *expected]))
            elif case == "roi":
                expected = tuple(report["roi"][2:])
                err.check_raise(cam.set_resolution(*expected))
                err.check_raise(cam.set_windowing(report["roi"]))
            else:
                if a.model is None:
                    break
                det = nn.YOLO11(model=str(a.model), dual_buff=False)
                tile = image.load(str(a.tile), format=image.Format.FMT_RGB888)
                for _ in range(10):
                    det.detect(tile, conf_th=.20, iou_th=.70)

            cam.skip_frames(30)
            before = counters()
            start = time.monotonic_ns()
            deadline = start + int(a.seconds * 1e9)
            reads = []
            valid = []
            durations = []
            timeouts = wrong_sizes = 0
            while time.monotonic_ns() < deadline:
                f = cam.read(block=True, block_ms=400)
                now = time.monotonic_ns()
                reads.append(now)
                if f is None:
                    timeouts += 1
                    continue
                size = (f.width(), f.height())
                del f
                if size != expected:
                    wrong_sizes += 1
                    continue
                valid.append(now)
                if case == "roi_with_yolo":
                    begin = time.monotonic_ns()
                    det.detect(tile, conf_th=.20, iou_th=.70)
                    durations.append((time.monotonic_ns() - begin) / 1e6)
            summary = dict(stats(valid), frames=len(valid), timeouts=timeouts,
                           wrong_sizes=wrong_sizes, expected=list(expected))
            if durations:
                summary["yolo_p95_ms"] = statistics.quantiles(durations, n=100, method="inclusive")[94]
            report["cases"][case] = {"summary": summary, "before": before, "after": counters(),
                                      "read_returns_ns": reads, "valid_returns_ns": valid,
                                      "yolo_ms": durations}
            a.output.write_text(json.dumps(report, indent=2) + "\n")
            print("RESULT", case, json.dumps(summary), flush=True)
    finally:
        cam.close()


if __name__ == "__main__":
    main()
