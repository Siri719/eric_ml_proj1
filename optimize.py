"""Create optimized models: ONNX FP32 and ONNX INT8 (dynamic quantization). Output: weights/optimized/

    python optimize.py                      # uses weights/trained/best.pt (QUICK-mode image size)
    python optimize.py --weights weights/pretrained/yolov8s.pt --imgsz 640
Pruning is intentionally not included: unstructured pruning keeps tensors dense, so it does not make the
model smaller or faster without special sparse kernels, and structured pruning needs re-training.
"""
import argparse
from pathlib import Path

import yaml
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

from navdet.models import OPT_DIR, ROOT, TRAINED_DIR, ensure_pretrained


def build_variants(weights: str, imgsz: int, out_dir=OPT_DIR):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(weights).stem
    exported = Path(YOLO(weights).export(format="onnx", imgsz=imgsz, simplify=False, dynamic=False))
    fp32 = out / f"{stem}_fp32.onnx"
    fp32.write_bytes(exported.read_bytes())
    exported.unlink()
    int8 = out / f"{stem}_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)   # weights -> uint8
    return {"onnx_fp32": fp32, "onnx_int8": int8}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None)
    ap.add_argument("--imgsz", type=int, default=None, help="default: QUICK-mode size from configs/modes.yaml")
    a = ap.parse_args()
    w = a.weights or (str(TRAINED_DIR / "best.pt") if (TRAINED_DIR / "best.pt").exists() else None)
    if w is None:
        print("NOTE: no trained model yet -> optimizing the COCO-pretrained YOLOv8n (pipeline demo).")
        w = ensure_pretrained("yolov8n.pt")
    imgsz = a.imgsz or yaml.safe_load(open(ROOT / "configs" / "modes.yaml"))["quick"]["imgsz"]
    res = build_variants(w, imgsz)
    print(f"\nSource model: {w}  (image size {imgsz})  [{Path(w).stat().st_size / 1e6:.2f} MB]")
    for k, v in res.items():
        print(f"{k}: {v}  [{v.stat().st_size / 1e6:.2f} MB]")
