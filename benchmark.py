"""Benchmark models on CPU (and GPU if available): size, latency (mean/P95), FPS, optional accuracy.

    python benchmark.py                 # auto: trained model + its ONNX FP32/INT8 variants
    python benchmark.py --mode full     # more timing runs
    python benchmark.py --models fp32=weights/trained/best.pt int8=weights/optimized/best_int8.onnx
Outputs: results/benchmarks/benchmark_results.csv + benchmark_summary.md, results/graphs/*.png
Same images, same image size and same settings for every model. GPU rows only if CUDA exists.
"""
import argparse
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml
from ultralytics import YOLO

from navdet.device import cuda_available, device_name
from navdet.models import OPT_DIR, PRETRAINED_DIR, ROOT, TRAINED_DIR, onnx_imgsz

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def bench(weights, device, images, imgsz, runs, warmup):
    m = YOLO(str(weights), task="detect")
    half = device != "cpu" and str(weights).endswith(".pt")     # FP16 on GPU is the normal GPU setting
    tot, pre, inf, post = [], [], [], []
    for i in range(warmup + runs):                              # warm-up runs are not timed
        img = images[i % len(images)]
        if device != "cpu":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = m.predict(img, imgsz=imgsz, device=device, half=half, verbose=False)[0]
        if device != "cpu":
            torch.cuda.synchronize()                            # wait for the GPU before stopping the clock
        if i >= warmup:
            tot.append((time.perf_counter() - t0) * 1000)
            pre.append(r.speed["preprocess"]); inf.append(r.speed["inference"]); post.append(r.speed["postprocess"])
    tot = np.array(tot)
    return {"preprocess_ms": np.mean(pre), "inference_ms": np.mean(inf), "postprocess_ms": np.mean(post),
            "latency_mean_ms": tot.mean(), "latency_p95_ms": np.percentile(tot, 95), "fps": 1000 / tot.mean()}


def auto_models(include_s):
    base = TRAINED_DIR / "best.pt"
    demo = not base.exists()
    if demo:
        base = PRETRAINED_DIR / "yolov8n.pt"
    specs = {"YOLOv8n PyTorch FP32": base}
    for kind, label in (("fp32", "ONNX FP32"), ("int8", "ONNX INT8")):
        p = OPT_DIR / f"{base.stem}_{kind}.onnx"
        if p.exists():
            specs[f"YOLOv8n {label}"] = p
    if include_s and (PRETRAINED_DIR / "yolov8s.pt").exists():
        specs["YOLOv8s PyTorch FP32"] = PRETRAINED_DIR / "yolov8s.pt"
    return specs, demo


def main():
    modes = yaml.safe_load(open(ROOT / "configs" / "modes.yaml"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="quick", choices=["quick", "full"])
    ap.add_argument("--models", nargs="*", default=None, help="label=path pairs")
    ap.add_argument("--include-yolov8s", action="store_true")
    ap.add_argument("--images", default=None, help="folder of images (default: dataset test split, else data/samples)")
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--runs", type=int, default=None)
    ap.add_argument("--data", default=None, help="dataset yaml for accuracy columns (default: 3-class dataset if prepared)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-accuracy", action="store_true")
    a = ap.parse_args()
    imgsz = a.imgsz or modes[a.mode]["imgsz"]
    runs = a.runs or (20 if a.mode == "quick" else 100)
    warmup = 3 if a.mode == "quick" else 10

    if a.models:
        specs, demo = {s.split("=", 1)[0]: Path(s.split("=", 1)[1]) for s in a.models}, False
    else:
        specs, demo = auto_models(a.include_yolov8s)
    img_dir = Path(a.images) if a.images else None
    if img_dir is None:
        t = ROOT / "data" / "cone_barrier_stop" / "images" / "test"
        img_dir = t if t.exists() and any(t.iterdir()) else ROOT / "data" / "samples"
    files = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise SystemExit(f"No images in {img_dir}")
    images = [cv2.imread(str(f)) for f in files]
    data = a.data or (str(ROOT / "data" / "cone_barrier_stop.yaml")
                      if (ROOT / "data" / "cone_barrier_stop" / "images" / "test").exists() else None)
    print(f"Images: {img_dir} ({len(images)}) | imgsz {imgsz} | runs {runs} | accuracy data: {data if not a.no_accuracy else None}")
    if demo:
        print("NOTE: no trained model -> benchmarking COCO-pretrained demo weights (pipeline check only).")

    devices = ["cpu"] + (["0"] if cuda_available() else [])
    rows = []
    for label, path in specs.items():
        sz = imgsz
        if str(path).endswith(".onnx"):
            sz = onnx_imgsz(path)
            if sz != imgsz:
                print(f"WARNING {label}: exported at {sz}, benchmark uses {sz} for it (re-run optimize.py --imgsz {imgsz})")
        for dev in devices:
            if dev != "cpu" and str(path).endswith(".onnx"):
                continue                                    # onnxruntime CPU build: no GPU row for ONNX
            r = bench(path, dev, images, sz, runs, warmup)
            row = {"model": label, "device": "GPU" if dev != "cpu" else "CPU", "imgsz": sz,
                   "size_MB": Path(path).stat().st_size / 1e6, **r}
            if data and not a.no_accuracy and dev == "cpu":
                from val import evaluate
                try:
                    ev = evaluate(path, data, sz, "cpu", a.split, ROOT / "results" / "eval" / "bench")
                    row.update(precision=ev["precision"], recall=ev["recall"], mAP50=ev["mAP50"], **{"mAP50-95": ev["mAP50-95"]})
                except Exception as e:                       # e.g. model classes don't match dataset
                    print("accuracy skipped for", label, "->", e)
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})

    df = pd.DataFrame(rows).round(4)
    (ROOT / "results" / "benchmarks").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "graphs").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "benchmarks" / "benchmark_results.csv", index=False)

    # ---- summary with before/after comparison (CPU) ----
    cpu = df[df.device == "CPU"].set_index("model")
    base_name = next(iter(specs))
    lines = [f"# Benchmark summary\n", f"- Hardware: CPU ({torch.get_num_threads()} torch threads); GPU: "
             + (device_name() if cuda_available() else "NOT AVAILABLE - GPU benchmarking was not performed"),
             f"- Images: `{img_dir.name}` ({len(images)}), image size {imgsz}, {runs} timed runs after {warmup} warm-up runs",
             f"- Latency = preprocess + inference + postprocess (end to end)",
             "- Accuracy: " + (f"`{Path(data).name}` split `{a.split}`" if data and not a.no_accuracy else "not computed"),
             "- " + ("**DEMO weights (COCO pretrained) - NOT the 3-class model; accuracy here is not task accuracy.**" if demo else "Task model: trained 3-class YOLOv8n."),
             "", df.to_markdown(index=False), "", f"## Before vs after optimization (CPU, baseline = {base_name})", ""]
    b = cpu.loc[base_name]
    ba = []
    for name, r in cpu.iterrows():
        d = {"model": name, "size vs base": f"{r.size_MB / b.size_MB:.2f}x", "latency vs base": f"{r.latency_mean_ms / b.latency_mean_ms:.2f}x",
             "FPS": round(r.fps, 1)}
        if "mAP50" in cpu.columns and pd.notna(r.get("mAP50")) and pd.notna(b.get("mAP50")):
            d["mAP50 change"] = f"{r.mAP50 - b.mAP50:+.3f}"
        ba.append(d)
    lines += [pd.DataFrame(ba).to_markdown(index=False), "",
              "Latency/size ratios below 1.00x mean better than baseline. If INT8 shows >1.00x latency, dynamic",
              "INT8 was slower than FP32 on this CPU (quantize/dequantize overhead) - the numbers above are the actual measurements."]
    (ROOT / "results" / "benchmarks" / "benchmark_summary.md").write_text("\n".join(lines))

    # ---- graphs ----
    g = ROOT / "results" / "graphs"
    lab = df.model + "\n" + df.device
    for col, title, fn in (("fps", "FPS (higher is better)", "fps_comparison.png"),
                           ("latency_mean_ms", "Mean latency, ms (lower is better)", "latency_comparison.png")):
        plt.figure(figsize=(8, 4.5))
        bars = plt.bar(lab, df[col], yerr=(df.latency_p95_ms - df.latency_mean_ms) if col == "latency_mean_ms" else None, capsize=4,
                       color=["#00a8cc" if d == "CPU" else "#ff8c00" for d in df.device])
        plt.bar_label(bars, fmt="%.1f", padding=2)
        plt.title(title + (" (bars: mean, whisker: P95)" if col != "fps" else "")); plt.xticks(fontsize=7); plt.tight_layout()
        plt.savefig(g / fn, dpi=130); plt.close()
    sz = df.drop_duplicates("model")
    plt.figure(figsize=(8, 4.5)); bars = plt.bar(sz.model, sz.size_MB, color="#7b68ee"); plt.bar_label(bars, fmt="%.1f")
    plt.title("Model size, MB (lower is better)"); plt.xticks(fontsize=7); plt.tight_layout()
    plt.savefig(g / "model_size_comparison.png", dpi=130); plt.close()
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for x, (c, t) in zip(ax, (("size_MB", "Size ratio"), ("latency_mean_ms", "Latency ratio"), ("fps", "FPS ratio"))):
        v = (cpu[c] / cpu.loc[base_name, c])
        x.bar(v.index.str.replace("YOLOv8", "v8"), v.values, color="#00a8cc"); x.axhline(1, color="gray", ls="--")
        x.set_title(f"{t} vs {base_name.replace('YOLOv8', 'v8')} (CPU)", fontsize=9); x.tick_params(axis="x", labelsize=7)
    plt.tight_layout(); plt.savefig(g / "before_after_optimization.png", dpi=130); plt.close()
    print("\n" + (ROOT / "results" / "benchmarks" / "benchmark_summary.md").read_text())


if __name__ == "__main__":
    main()
