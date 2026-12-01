# Object Detection and Distance Estimation for Robotics Navigation

A computer vision-based robotics navigation project that detects **traffic cones, road barriers and stop signs** using YOLOv8n (transfer learning), estimates object distances in metres using the pinhole camera model, compares optimized models (ONNX FP32 / INT8), and provides an interactive Streamlit dashboard.

**Author:** Manchi Siri Nandana

**GitHub:** [siri719](https://github.com/siri719)

---

## ⚠️ HONEST STATUS

| Item | Status |
|---|---|
| Code: data preparation, training, validation, detection, distance estimation, ONNX/INT8, benchmarking and dashboard | Implemented and executed |
| **3-class model (cone / barrier / stop_sign) trained** | Not completed yet. Dedicated dataset preparation and training must be completed locally |
| Results shown in this README | COCO-pretrained demonstration weights on COCO128. These demonstrate pipeline functionality, not three-class model performance |
| GPU benchmark | Not performed in the available CPU-only build environment |
| Distance accuracy | Estimates only; not validated against measured ground truth. Camera calibration is pending |

BDD100K does not provide separate cone and road barrier classes or a dedicated stop-sign class. The planned dataset sources are Open Images V7 (cone and stop sign) and a suitable Roboflow Universe barrier dataset.

---

## Windows + PyCharm: Step by Step

**STEP 1 – Clone the Repository**

Open the PyCharm terminal or Windows Command Prompt:

```bash
git clone https://github.com/siri719/eric_ml_proj1.git
cd eric_ml_proj1
```

**STEP 2 – Open in PyCharm**

Open PyCharm:

File → Open → Select the extracted or cloned `eric_ml_proj1` folder.

Open the Terminal tab at the bottom of PyCharm.

**STEP 3 – Create a Virtual Environment**

Python 3.10–3.12 is recommended.

```bash
python -m venv venv
venv\Scripts\activate
```

Then configure the interpreter:

File → Settings → Project → Python Interpreter → Add Interpreter → Existing → Select `venv\Scripts\python.exe`.

**STEP 4 – Install Dependencies**

```bash
pip install -r requirements.txt
```

For NVIDIA GPU support, install the compatible CUDA version of PyTorch first. Check the official PyTorch installation instructions for your CUDA version.

The project automatically selects GPU when CUDA is available.

Optional test:

```bash
python -m unittest discover -s tests
```

**STEP 5 – Download and Prepare the Dataset**

Install FiftyOne:

```bash
pip install fiftyone
```

Download Open Images V7 annotations:

```bash
python scripts/download_openimages.py --max-samples 600
```

This downloads available annotations for traffic cones and stop signs.

For road barriers:

1. Visit https://universe.roboflow.com
2. Search for a suitable road barrier dataset.
3. Select a dataset with annotated bounding boxes.
4. Download it in YOLOv8 format.

Then run:

```bash
python scripts/download_barriers.py --zip C:\path\to\downloaded.zip --class-name barrier
```

Prepare and validate the combined dataset:

```bash
python scripts/prepare_dataset.py
python scripts/check_dataset.py
```

The dataset preparation script maps the classes into the following fixed order:

| Class ID | Object |
|---|---|
| 0 | Cone |
| 1 | Barrier |
| 2 | Stop Sign |

The dataset is split into training, validation and testing sets using an 80:10:10 ratio.

Before training, ensure that the dataset validation script reports:

```text
RESULT: OK
```

**STEP 6 – Train the Model**

Run the training script:

```bash
python train.py
```

The default QUICK mode uses YOLOv8n, 512-pixel input resolution, 30 epochs, early stopping and a frozen backbone.

The trained weights are saved in:

```text
weights/trained/best.pt
weights/trained/last.pt
```

For a quick test:

```bash
python train.py --epochs 10
```

For a longer training run:

```bash
python train.py --mode full
```

**Important:** Training the dedicated three-class model is still pending. The dataset must contain annotations for all three classes before training.

**STEP 7 – Validate the Model**

Evaluate the trained model on the held-out test dataset:

```bash
python val.py --split test
```

Evaluation outputs include:

- Precision
- Recall
- F1-score
- mAP50
- mAP50-95
- Per-class evaluation
- Confusion matrix

Results are saved under `results/eval/`.

**STEP 8 – Image Detection with Distance Estimation**

For a single image:

```bash
python predict.py --source path\to\image.jpg
```

For a folder of images:

```bash
python predict.py --source path\to\folder
```

Annotated images are saved in:

```text
results/predictions/
```

**STEP 9 – Video and Webcam Detection**

For video:

```bash
python predict.py --source path\to\video.mp4
```

For webcam:

```bash
python predict.py --source 0
```

**STEP 10 – Launch the Streamlit Dashboard**

```bash
streamlit run app.py
```

The dashboard includes:

- Overview
- Object Detection
- Distance Estimation
- Performance Monitoring
- Configuration

Users can select the model, device, confidence threshold, NMS settings, resolution and camera parameters.

**STEP 11 – Export Optimized Models**

```bash
python optimize.py
```

The script exports:

- ONNX FP32 model
- ONNX INT8 quantized model

The optimized models are saved under:

```text
weights/optimized/
```

**STEP 12 – Run Performance Benchmarking**

```bash
python benchmark.py
```

For an optional YOLOv8s comparison:

```bash
python benchmark.py --include-yolov8s
```

Benchmark outputs include:

- Inference latency
- FPS
- Model size
- Precision and recall
- mAP metrics
- Performance comparison graphs

Results are saved under:

```text
results/benchmarks/
results/graphs/
```

---

## How It Works

```text
Image / Video / Webcam
          |
          v
    YOLOv8 Object Detection
          |
          v
    Bounding Box Extraction
          |
          v
 Non-Maximum Suppression (NMS)
          |
          v
    Object Classification
          |
          v
    Distance Estimation
          |
          v
 Annotated Detection Output
          |
          v
  Streamlit Visualization
```

## Distance Estimation

The project uses the pinhole camera model to estimate the distance between the camera and detected objects.

**Formula:**

\[
Z = \frac{f \times H}{h}
\]

Where:

- Z = Estimated distance (metres)
- f = Camera focal length (pixels)
- H = Actual object height (metres)
- h = Detected bounding-box height (pixels)

The current configured object heights are:

| Object | Approximate Height |
|---|---:|
| Cone | 0.70 m |
| Barrier | 1.00 m |
| Stop Sign | 0.75 m |

Actual object dimensions should be measured and updated for reliable estimates.

**Limitations:** Distance estimation is affected by camera calibration, object dimensions, camera tilt, occlusion, lens distortion and bounding-box accuracy.

## Model Optimization

The project implements two model formats:

**ONNX FP32**
- Exports the YOLOv8 model into ONNX format.
- Supports inference through ONNX Runtime.

**ONNX INT8**
- Applies dynamic INT8 quantization.
- Reduces model size.
- Allows comparison of inference speed and detection performance.

Dynamic quantization can introduce additional processing overhead, so a smaller model does not necessarily mean faster inference.

## Project Structure

```text
eric_ml_proj1/
│
├── navdet/
├── configs/
├── scripts/
├── weights/
│   ├── trained/
│   └── optimized/
│
├── data/
├── results/
│   ├── benchmarks/
│   ├── graphs/
│   ├── predictions/
│   └── eval/
│
├── tests/
│
├── train.py
├── val.py
├── predict.py
├── optimize.py
├── benchmark.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Results Available So Far – Pipeline Demonstration Only

The following results were obtained using COCO-pretrained demonstration weights on COCO128. They are not results from the intended three-class model.

| Model | Size (MB) | Mean Latency (ms) | FPS | Precision | Recall | mAP50 |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n PyTorch FP32 | 6.55 | 51.9 | 19.3 | 0.658 | 0.534 | 0.605 |
| YOLOv8n ONNX FP32 | 12.76 | 58.2 | 17.2 | 0.676 | 0.510 | 0.593 |
| YOLOv8n ONNX INT8 | 3.43 | 82.1 | 12.2 | 0.724 | 0.452 | 0.570 |
| YOLOv8s PyTorch FP32 | 22.59 | 126.0 | 7.9 | 0.753 | 0.654 | 0.733 |

**Environment:** CPU-only, 1-vCPU Linux build environment.

INT8 reduced the ONNX model size but was slower in the tested CPU environment.

GPU benchmarking has not yet been performed.

## What Was Tested

- Unit testing of implemented modules.
- Image, folder and video detection pipeline.
- Distance estimation execution.
- ONNX FP32 export and inference.
- ONNX INT8 quantization and inference.
- CPU benchmarking and graph generation.
- Training and model-saving workflow test.
- Streamlit startup and application health checks.

The dedicated three-class training, GPU benchmarking, webcam testing and real-world distance validation remain pending.

## Future Improvements

- Train the dedicated cone, barrier and stop-sign detection model.
- Improve camera calibration and distance accuracy.
- Validate distance estimates using real-world measurements.
- Evaluate GPU acceleration.
- Explore TensorRT and OpenVINO deployment.
- Implement object tracking for continuous obstacle monitoring.
- Integrate the perception pipeline with ROS/ROS2 for autonomous robotic navigation.

## Technologies Used

`Python` · `YOLOv8` · `PyTorch` · `OpenCV` · `ONNX` · `ONNX Runtime` · `NumPy` · `Pandas` · `Streamlit` · `Matplotlib`

---

**Author:** Manchi Siri Nandana

**GitHub Profile:** https://github.com/siri719

**Repository:** https://github.com/siri719/eric_ml_proj1
