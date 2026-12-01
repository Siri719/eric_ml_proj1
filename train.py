"""Fine-tune pretrained YOLOv8n on cone / barrier / stop_sign (transfer learning).

    python train.py                 # QUICK mode (default)
    python train.py --mode full     # longer training, larger images
    python train.py --epochs 5      # override any setting (also --batch --imgsz --model --device)
"""
import argparse
import json
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

from navdet.device import resolve_device
from navdet.models import TRAINED_DIR, ensure_pretrained

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser()
p.add_argument("--mode", default="quick", choices=["quick", "full"])
p.add_argument("--data", default=str(ROOT / "data" / "cone_barrier_stop.yaml"))
p.add_argument("--model", default=None, help="pretrained checkpoint name, e.g. yolov8n.pt (default from mode)")
for k in ("epochs", "imgsz", "batch", "patience", "freeze", "workers"):
    p.add_argument(f"--{k}", type=int, default=None)
for k in ("lr0", "lrf"):
    p.add_argument(f"--{k}", type=float, default=None)
p.add_argument("--device", default="auto", help="auto | cpu | cuda")
p.add_argument("--name", default="nav_yolov8n")
p.add_argument("--allow-missing-classes", action="store_true")
a = p.parse_args()

cfg = yaml.safe_load(open(ROOT / "configs" / "modes.yaml"))[a.mode]
for k in ("model", "epochs", "imgsz", "batch", "patience", "freeze", "workers", "lr0", "lrf"):
    if getattr(a, k, None) is not None:
        cfg[k] = getattr(a, k)

# ---- refuse to train a "three-class" model without data for all three classes ----
d = yaml.safe_load(open(a.data))
root = Path(d["path"])
root = root if root.is_absolute() else ROOT / root
names = {int(k): v for k, v in d["names"].items()}
counts = {v: 0 for v in names.values()}
lab_dir = root / str(d["train"]).replace("images", "labels", 1)     # e.g. images/train -> labels/train
for lab in lab_dir.glob("*.txt") if lab_dir.exists() else []:
    for line in lab.read_text().split("\n"):
        if line.strip():
            counts[names[int(line.split()[0])]] += 1
print("Training instances per class:", counts)
if sum(counts.values()) == 0:
    raise SystemExit("No training data found. Run:  python scripts/prepare_dataset.py  (see README step 5)")
missing = [c for c, n in counts.items() if n == 0]
if missing and not a.allow_missing_classes:
    raise SystemExit(f"No training annotations for {missing}. Add a dataset for them, or pass "
                     "--allow-missing-classes (then those classes are NOT trained).")

device, note = resolve_device(a.device)
print(f"Mode={a.mode} device={device} {note}\nSettings: {cfg}")
model = YOLO(ensure_pretrained(cfg["model"]))
model.train(data=a.data, epochs=cfg["epochs"], imgsz=cfg["imgsz"], batch=cfg["batch"], patience=cfg["patience"],
            lr0=cfg["lr0"], lrf=cfg["lrf"], freeze=cfg["freeze"], workers=cfg["workers"], device=device,
            project=str(ROOT / "runs"), name=a.name, exist_ok=True, plots=True, pretrained=True)

# ---- collect outputs ----
run = Path(model.trainer.save_dir)
TRAINED_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy(run / "weights" / "best.pt", TRAINED_DIR / "best.pt")
shutil.copy(run / "weights" / "last.pt", TRAINED_DIR / "last.pt")
out = ROOT / "results" / "eval" / "train"
out.mkdir(parents=True, exist_ok=True)
for f in ("results.csv", "results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
          "BoxF1_curve.png", "BoxPR_curve.png", "BoxP_curve.png", "BoxR_curve.png"):
    if (run / f).exists():
        shutil.copy(run / f, out / f)
(out / "training_settings.json").write_text(json.dumps({**cfg, "mode": a.mode, "device": device,
                                                        "train_instances": counts}, indent=2))
print("\nSaved weights/trained/best.pt and last.pt; curves + logs in results/eval/train/")
print("Next: python val.py --split test")
