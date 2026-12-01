# Object Detection and Distance Estimation for Robotics Navigation

Detects **traffic cones, road barriers and stop signs** with YOLOv8n (transfer learning), estimates each object's
distance in metres with the pinhole camera model, compares optimized models (ONNX FP32 / INT8) and ships a dark
Streamlit dashboard.

**Author:** Manchi Siri Nandana · 9121360719 · sirinandanamanchi@gmail.com

---
## ⚠️ HONEST STATUS (read first)

| Item | Status |
|---|---|
| Code: data prep, training, validation, detection, distance, ONNX/INT8, benchmark, dashboard | ✅ implemented and executed (see "What was tested") |
| **3-class model (cone / barrier / stop_sign) trained** | ❌ **NOT done yet** - the build environment had no access to cone/barrier datasets (no BDD100K / Open Images / Roboflow access), no GPU, 1 CPU core. **You must run steps 5-7 on your laptop.** |
| Results shown in this README | COCO-**pretrained demo** weights on COCO128. They prove the pipeline works; they are **not** results for your three classes |
| GPU benchmark | ❌ not performed (no GPU in the build environment) - `benchmark.py` adds GPU rows automatically when CUDA exists |
| Distance accuracy | estimates only; not validated against measured ground truth; camera not calibrated |

BDD100K has no cone / barrier class and only a generic "traffic sign" (no separate stop sign), so it cannot be the labelled source for these classes
(verify yours with `python scripts/check_bdd_classes.py <labels.json>`). The dataset plan is Open Images V7 (cone, stop sign) + a Roboflow Universe barrier dataset.

---
## Windows + PyCharm: step by step

**STEP 1 - Extract** `eric_nav_detection_FINAL.zip` (right-click → Extract All), e.g. to `C:\Projects\eric-nav-detection`.

**STEP 2 - Open in PyCharm:** File → Open → select the extracted `eric-nav-detection` folder. Open the **Terminal** tab (bottom of PyCharm); all commands below run there.

**STEP 3 - Virtual environment** (Python 3.10-3.12 recommended):
```bash
python -m venv venv
venv\Scripts\activate
```
Then PyCharm: File → Settings → Project → Python Interpreter → Add Interpreter → Existing → pick `venv\Scripts\python.exe`.

**STEP 4 - Install dependencies:**
```bash
pip install -r requirements.txt
```
*NVIDIA GPU?* Install the CUDA build of PyTorch first (check your CUDA version at pytorch.org), e.g.:
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121` then `pip install -r requirements.txt`.
The project uses the GPU automatically if CUDA is available.

Quick check that everything works (optional): `python -m unittest discover -s tests`

**STEP 5 - Get REAL annotated data, then prepare it** (the critical step - nothing is generated or invented):
```bash
pip install fiftyone
python scripts/download_openimages.py --max-samples 600
```
→ downloads Open Images V7 boxes for *Traffic cone* and *Stop sign* into `data\raw\openimages` and registers them in `configs\sources.yaml`.
(The script reports any class that has no annotations. Needs internet; the first run also sets up FiftyOne's database.)

**Barriers** (Open Images has no suitable class): go to https://universe.roboflow.com → search "road barrier" → choose a dataset with real
box annotations → Download Dataset → format **YOLOv8** → download zip. Then:
```bash
python scripts/download_barriers.py --zip C:\path\to\downloaded.zip --class-name barrier
```
(`--class-name` must be the class name written in that dataset's `data.yaml`.) The same script can add *more* cone / stop-sign data from Roboflow:
`--name cones2 --class-name "traffic cone" --target cone`.

Merge everything into one clean dataset and check it:
```bash
python scripts/prepare_dataset.py
python scripts/check_dataset.py
```
`prepare_dataset.py` maps classes to the fixed order `0 cone, 1 barrier, 2 stop_sign`, drops invalid boxes / unmapped classes / images without
target labels, removes duplicate images across all sources, re-splits 80/10/10 into train/val/test (no image in two splits), writes
`data\cone_barrier_stop.yaml` (absolute path - needed on Windows) and `results\eval\dataset_stats.json`.
`check_dataset.py` must print `RESULT: OK` and must **not** warn about a class with no annotations before you train.
(Near-duplicate photos that are not byte-identical are not detected - mention this as a limitation.)

**STEP 6 - Train (QUICK mode is the default):**
```bash
python train.py
```
It refuses to train if any of the three classes has no annotations. Saves `weights\trained\best.pt`, `last.pt`, and curves/logs in `results\eval\train\`.
Quick mode = YOLOv8n, 512 px, 30 epochs, early stopping (patience 10), backbone frozen; settings in `configs\modes.yaml`.
Time depends on your hardware (hours on a CPU laptop is possible; use fewer epochs e.g. `python train.py --epochs 10` to test first). Longer run: `python train.py --mode full`.

**STEP 7 - Validate on the held-out TEST split** (precision, recall, F1, mAP50, mAP50-95, per-class table, confusion matrix):
```bash
python val.py --split test
```
Outputs in `results\eval\` (`best_metrics.json`, `best_per_class.csv`, `best_confusion_matrix.png`).

**STEP 8 - Image detection with distances:**
```bash
python predict.py --source path\to\image.jpg
python predict.py --source path\to\folder_of_images
```
Annotated images → `results\predictions\`, table → `results\predictions\detections.csv`.

**STEP 9 - Video (or webcam):**
```bash
python predict.py --source path\to\video.mp4
python predict.py --source 0
```
**STEP 10 - Dashboard:**
```bash
streamlit run app.py
```
Opens in your browser. Tabs: Overview, Detection (image / video / webcam snapshot), Distance, Performance, Configuration. Pick the model, device, confidence,
NMS, resolution and camera settings in the sidebar. Missing GPU / models give messages instead of crashes.

**STEP 11 - Export optimized models** (ONNX FP32 + ONNX INT8 into `weights\optimized\`):
```bash
python optimize.py
```
**STEP 12 - Benchmark** (CPU always, GPU if available; also measures accuracy on the test split):
```bash
python benchmark.py
python benchmark.py --include-yolov8s      # optional larger-model comparison
```
Outputs: `results\benchmarks\benchmark_results.csv`, `benchmark_summary.md`, graphs in `results\graphs\` (FPS, latency, model size, before-vs-after).

**Calibrate the camera (recommended before trusting distances):** put a cone at a measured distance (say 3 m), photograph it at the resolution you will use, measure its pixel height, then
`python scripts/calibrate_focal.py --object cone --distance 3.0 --pixel-height 168 --image-width 1280`. This writes `configs\camera.yaml` (`f = h·Z/H`).

---
## How it works
```
image/video ─► YOLOv8n (PyTorch / ONNX) ─► boxes ─► NMS ─► Z = f·H/h ─► "CONE 1.5 m 0.87" overlay + FPS
                                                        ▲
                         configs/camera.yaml · configs/objects.yaml
```
| Path | Role |
|---|---|
| `navdet/detector.py` · `distance.py` · `device.py` · `models.py` | detector + drawing · distance math · CUDA/CPU choice · weight discovery |
| `train.py` `val.py` `predict.py` `optimize.py` `benchmark.py` `app.py` | the pipeline scripts and dashboard |
| `scripts/` | `download_openimages`, `download_barriers`, `prepare_dataset`, `check_dataset`, `calibrate_focal`, `check_bdd_classes` |
| `configs/` | `camera.yaml`, `objects.yaml` (real sizes), `modes.yaml` (QUICK/FULL), `sources.yaml` (raw datasets) |
| `tests/` | 11 unit tests (distance, dataset tools, detector) |

### Distance estimation
**Z = (f × H) / h** - Z distance (m), f focal length (px), H real object height (m), h box height (px). `f = (W/2)/tan(HFOV/2)` if only the field of view
is known; it rescales with image width. Sizes per class: cone 0.70 m, barrier 1.00 m, stop sign 0.75 m (`configs\objects.yaml` - **measure your own objects**).
Width-based estimation is supported (`use: width|mean`). Invalid/tiny boxes give no distance; a box touching the image border (partial object) switches to the other axis, or gives
no distance if both axes are cut (marked `*`). **Limitations:** an estimate, not ground truth; errors from uncalibrated cameras, wrong real sizes, camera tilt, occlusion,
lens distortion; error grows with distance (1-pixel box error matters more for far objects).

### Optimization
`optimize.py`: ONNX FP32 export, then ONNX Runtime dynamic INT8 quantization (weights → 8-bit). Advantages: ~3.7x smaller file than ONNX FP32, portable runtime, small accuracy change.
Limitations: dynamic quantization adds quantize/dequantize overhead on convolutions and can be *slower* than FP32 on a CPU (measured below); static INT8 with calibration data, TensorRT or
OpenVINO would be the next step. YOLOv8s is the optional larger model (more accurate, slower). Pruning is not implemented: unstructured pruning leaves dense tensors (no size/speed gain) and structured pruning needs re-training.

---
## Results available so far - PIPELINE DEMO ONLY (COCO-pretrained weights, COCO128, **not** the 3-class model)
Environment: 1-vCPU Linux sandbox, CPU only, 512 px, 20 timed runs after 3 warm-up on 6 sample images, latency = pre+inference+post. Accuracy = COCO128 (80 classes; part of the weights' training data, so optimistic).

| Model | Size MB | Mean ms | P95 ms | FPS | P | R | mAP50 | mAP50-95 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| YOLOv8n PyTorch FP32 | 6.55 | 51.9 | 58.3 | 19.3 | 0.658 | 0.534 | 0.605 | 0.451 |
| YOLOv8n ONNX FP32 | 12.76 | 58.2 | 66.8 | 17.2 | 0.676 | 0.510 | 0.593 | 0.451 |
| YOLOv8n ONNX INT8 | 3.43 | 82.1 | 100.9 | 12.2 | 0.724 | 0.452 | 0.570 | 0.431 |
| YOLOv8s PyTorch FP32 | 22.59 | 126.0 | 140.2 | 7.9 | 0.753 | 0.654 | 0.733 | 0.575 |

INT8 is 0.27x the size of ONNX FP32 but **slower** here (1.58x the latency of the PyTorch baseline) and −0.035 mAP50. **GPU: not performed.** Graphs: `results\graphs\`, full summary: `results\benchmarks\benchmark_summary.md`.
Sample outputs (`results\samples\`) come from the COCO demo weights - e.g. a stop sign labelled with an estimated distance using an **uncalibrated** camera.

**After you train:** re-run steps 7, 11, 12 and replace this section with your real 3-class results.

## What was tested (build environment)
Executed successfully: 11 unit tests; image / folder / video detection with distance; ONNX FP32 and INT8 export + inference; benchmark with accuracy columns and graphs;
a 1-epoch run of `train.py` (on COCO128, to test the training/saving code; its weights were deleted); Streamlit start-up plus image and video paths (Streamlit test harness with a mocked file
uploader, and a real server health check).
**Not executed:** dataset download scripts against the real servers, training on the 3-class data, GPU runs, webcam, a real browser session on Windows.

## Future improvements
Camera calibration with a checkerboard, static INT8 / TensorRT / OpenVINO, perceptual-hash de-duplication, tracking, bird's-eye homography, multi-frame distance smoothing.
