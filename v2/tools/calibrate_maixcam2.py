"""Fit one camera mode on the PC and report held-out board reprojection error."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def describe(errors):
    errors = np.concatenate(errors)
    return dict(rms_px=float(np.sqrt(np.mean(errors**2))),
                median_px=float(np.median(errors)), p95_px=float(np.quantile(errors, .95)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True, help="One capture folder, or one folder of full frames")
    p.add_argument("--output", type=Path, required=True, help="New output folder")
    p.add_argument("--cols", type=int, default=9, help="Inner corners across")
    p.add_argument("--rows", type=int, default=6, help="Inner corners down")
    p.add_argument("--square-mm", type=float, required=True, help="Measured print size per square")
    a = p.parse_args()
    if min(a.cols, a.rows) < 3 or not np.isfinite(a.square_mm) or a.square_mm <= 0:
        p.error("Invalid chessboard dimensions")
    if a.output.exists():
        p.error("Choose a new output folder")
    paths = sorted(f for f in a.images.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".nv21"))
    capture = a.images / "capture.json"
    meta = json.loads(capture.read_text(encoding="utf-8")) if capture.is_file() else None
    board = np.zeros((a.cols*a.rows, 3), np.float32)
    board[:, :2] = np.mgrid[:a.cols, :a.rows].T.reshape(-1, 2) * a.square_mm
    size = None
    kept, skipped = [], {}
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    for f in paths:
        data = np.fromfile(f, dtype=np.uint8)
        if f.suffix.lower() == ".nv21":
            if not meta or meta.get("camera_format") != "nv21" or not meta.get("delivered_size"):
                p.error("NV21 requires capture.json with delivered_size and camera_format=nv21")
            width, height = meta["delivered_size"]
            if width % 2 or height % 2 or data.size != width*height*3//2:
                p.error(f"Unexpected packed NV21 dimensions or byte count: {f.name}")
            im = data[:width*height].reshape(height, width)
        else:
            # imdecode handles Windows folders that contain non-ASCII characters.
            im = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if im is None:
            skipped[f.name] = "decode_failed"
            continue
        if size is None:
            size = im.shape[::-1]
        if size != im.shape[::-1]:
            p.error(f"Mixed image sizes in one calibration: {f.name}")
        ok, pts = cv2.findChessboardCornersSB(im, (a.cols, a.rows), flags)
        if not ok:
            skipped[f.name] = "board_not_found"
            continue
        pts = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        if any(min(np.mean(np.linalg.norm(pts - q, axis=2)),
                   np.mean(np.linalg.norm(pts - q[::-1], axis=2))) < 8 for _, q in kept):
            skipped[f.name] = "near_duplicate_pose"
            continue
        kept.append((f.name, pts))
        print(f"Detected {f.name}", flush=True)
    if len(kept) < 15:
        p.error(f"Only {len(kept)} distinct usable views; take at least 15 and aim for 20–25")
    train = [row for i, row in enumerate(kept) if i % 5 != 4]
    held = [row for i, row in enumerate(kept) if i % 5 == 4]
    pts = [q for _, q in train]
    _, k, d, rvecs, tvecs = cv2.calibrateCamera([board]*len(train), pts, size, None, None)
    if not np.isfinite(k).all() or not np.isfinite(d).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise RuntimeError("Calibration produced invalid intrinsics")

    def residual(q, r, t):
        projected, _ = cv2.projectPoints(board, r, t, k, d)
        return np.linalg.norm(q - projected, axis=2).ravel()

    fit_errors = [residual(q, r, t) for q, r, t in zip(pts, rvecs, tvecs)]
    held_errors = []
    for name, q in held:
        ok, r, t = cv2.solvePnP(board, q, k, d)
        if not ok:
            raise RuntimeError(f"Cannot estimate held-out board pose for {name}")
        held_errors.append(residual(q, r, t))
    all_pts = np.concatenate(pts).reshape(-1, 2)
    coverage = np.ptp(all_pts, axis=0) / np.asarray(size)
    report = dict(image_size=list(size), inner_corners=[a.cols, a.rows], square_mm=a.square_mm,
                  training=describe(fit_errors), held_out=describe(held_errors),
                  training_extent_fraction=coverage.tolist(), held_out_pose_refitted=True,
                  held_out_views={name:describe([e]) for (name, _), e in zip(held, held_errors)},
                  skipped=skipped, camera_matrix=k.tolist(), distortion=d.ravel().tolist())
    if min(coverage) < .6:
        report["coverage_note"] = "Corners cover less than 60% on at least one axis; retake edge views."
    if meta is not None:
        report["capture"] = meta
    a.output.mkdir(parents=True)
    path = a.output / "calibration.yaml"
    fs = cv2.FileStorage("calibration.yaml", cv2.FILE_STORAGE_WRITE | cv2.FILE_STORAGE_MEMORY)
    fs.write("distortion_model", "brown_conrady")
    fs.write("image_width", size[0])
    fs.write("image_height", size[1])
    fs.write("camera_matrix", k)
    fs.write("rectified_camera_matrix", k)
    fs.write("distortion_coefficients", d)
    path.write_text(fs.releaseAndGetString(), encoding="utf-8")
    (a.output / "calibration-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({s:report[s] for s in ("image_size", "training", "held_out", "training_extent_fraction")},
                     indent=2))


if __name__ == "__main__":
    main()
