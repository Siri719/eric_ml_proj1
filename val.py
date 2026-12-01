"""Validate a model: precision, recall, F1, mAP50, mAP50-95, per-class table, confusion matrix.

    python val.py                       # trained model on the TEST split
    python val.py --weights weights/optimized/best_int8.onnx
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from navdet.device import resolve_device
from navdet.models import ROOT, TRAINED_DIR, ensure_pretrained


def evaluate(weights, data, imgsz=512, device="auto", split="test", out_dir=None, batch=8):
    out_dir = Path(out_dir or ROOT / "results" / "eval")
    dev, _ = resolve_device(device, str(weights))
    m = YOLO(str(weights), task="detect")
    r = m.val(data=str(data), imgsz=imgsz, device=dev, split=split, plots=True, batch=batch,
              project=str((out_dir / "val_runs").resolve()), name=Path(weights).stem, exist_ok=True, verbose=False)
    b = r.box
    p, rc = float(b.mp), float(b.mr)
    out = {"weights": str(weights), "data": str(data), "split": split, "imgsz": imgsz,
           "precision": p, "recall": rc, "f1": 2 * p * rc / (p + rc + 1e-16),
           "mAP50": float(b.map50), "mAP50-95": float(b.map), "per_class": {}}
    for i, c in enumerate(b.ap_class_index):
        out["per_class"][r.names[int(c)]] = {"precision": float(b.p[i]), "recall": float(b.r[i]), "f1": float(b.f1[i]),
                                             "AP50": float(b.ap50[i]), "AP50-95": float(b.ap[i])}
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(weights).stem
    cm = out_dir / f"{stem}_confusion_matrix.png"
    if (Path(r.save_dir) / "confusion_matrix.png").exists():
        shutil.copy(Path(r.save_dir) / "confusion_matrix.png", cm)
        out["confusion_matrix"] = str(cm)
    (out_dir / f"{stem}_metrics.json").write_text(json.dumps(out, indent=2))
    with open(out_dir / f"{stem}_per_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "AP50", "AP50-95"])
        for k, v in out["per_class"].items():
            w.writerow([k, *[round(v[x], 4) for x in ("precision", "recall", "f1", "AP50", "AP50-95")]])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data", default=str(ROOT / "data" / "cone_barrier_stop.yaml"))
    ap.add_argument("--imgsz", type=int, default=512)
    ap.add_argument("--split", default="test")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    w = a.weights or (str(TRAINED_DIR / "best.pt") if (TRAINED_DIR / "best.pt").exists() else None)
    if not w:
        raise SystemExit("No trained model at weights/trained/best.pt. Train first:  python train.py")
    res = evaluate(w, a.data, a.imgsz, a.device, a.split)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, indent=2))
