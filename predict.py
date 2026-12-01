"""Detect + estimate distance on an image, a folder of images, a video, or a webcam.

    python predict.py --source data/samples/000000000151.jpg
    python predict.py --source my_video.mp4
    python predict.py --source 0            # webcam
"""
import argparse
import csv
import time
from pathlib import Path

import cv2

from navdet.detector import Detector, draw
from navdet.distance import Camera, DistanceEstimator
from navdet.models import ROOT, TRAINED_DIR, ensure_pretrained

ap = argparse.ArgumentParser()
ap.add_argument("--weights", default=None, help="default: weights/trained/best.pt, else COCO demo weights")
ap.add_argument("--source", required=True)
ap.add_argument("--camera", default=None, help="camera yaml (default configs/camera.yaml)")
ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
ap.add_argument("--imgsz", type=int, default=512)
ap.add_argument("--device", default="auto")
ap.add_argument("--out", default=str(ROOT / "results" / "predictions"))
a = ap.parse_args()

weights = a.weights or (str(TRAINED_DIR / "best.pt") if (TRAINED_DIR / "best.pt").exists() else None)
if weights is None:
    print("NOTE: no trained model yet -> using COCO-pretrained YOLOv8n (demo: detects stop signs but NOT cones/barriers).")
    weights = ensure_pretrained("yolov8n.pt")
cam = Camera.from_yaml(a.camera)
if not cam.calibrated:
    print("WARNING: camera is not calibrated (configs/camera.yaml) -> distances are rough estimates only.")
det = Detector(weights, a.device, a.imgsz, a.conf, a.iou, DistanceEstimator(cam))
print(f"Model: {weights} | device: {det.device} {det.device_note}")
out_dir = Path(a.out)
out_dir.mkdir(parents=True, exist_ok=True)
IMG = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
rows = []


def log(src, frame_idx, dets, verbose=True):
    for d in dets:
        rows.append([src, frame_idx, d["name"], round(d["conf"], 3),
                     "" if d["distance_m"] is None else round(d["distance_m"], 2), d["method"], d["partial"]])
        dist = "n/a" if d["distance_m"] is None else f"{d['distance_m']:.2f} m"
        if verbose:
            print(f"  {d['name']:10s} conf {d['conf']:.2f}  distance {dist}" + ("  (partial)" if d["partial"] else ""))


src = int(a.source) if a.source.isdigit() else a.source
paths = [Path(src)] if not isinstance(src, int) and Path(src).is_file() and Path(src).suffix.lower() in IMG else \
    sorted(q for q in Path(src).glob("*") if q.suffix.lower() in IMG) if not isinstance(src, int) and Path(src).is_dir() else []
if paths:
    for pth in paths:
        img = cv2.imread(str(pth))
        if img is None:
            print("Cannot read", pth)
            continue
        dets, lat = det.detect(img)
        print(pth.name)
        log(pth.name, 0, dets)
        cv2.imwrite(str(out_dir / pth.name), draw(img, dets, 1 / lat))
    print("Saved annotated images to", out_dir)
else:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {a.source}")
    w, h = int(cap.get(3)), int(cap.get(4))
    name = "webcam_out.mp4" if isinstance(src, int) else Path(src).stem + "_out.mp4"
    vw = cv2.VideoWriter(str(out_dir / name), cv2.VideoWriter_fourcc(*"mp4v"), cap.get(5) or 25, (w, h))
    n, t0 = 0, time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok or (isinstance(src, int) and n >= 300):   # webcam: stop after 300 frames
            break
        dets, lat = det.detect(frame)
        log(a.source, n, dets, verbose=(n % 30 == 0))
        vw.write(draw(frame, dets, 1 / lat))
        n += 1
    vw.release()
    print(f"{n} frames, avg {n / (time.perf_counter() - t0):.1f} FPS -> {out_dir / name}")
with open(out_dir / "detections.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["source", "frame", "class", "confidence", "distance_m", "method", "partial"])
    wr.writerows(rows)
