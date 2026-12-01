# Object Detection and Distance Estimation for Robotics Navigation

A computer vision-based robotics navigation project that detects traffic cones, road barriers and stop signs using YOLOv8n (transfer learning), estimates object distances in metres using the pinhole camera model, compares optimized models (ONNX FP32 / INT8), and provides an interactive Streamlit dashboard.

**Author:** Manchi Siri Nandana

**GitHub:** [siri719](https://github.com/siri719)

**Repository:** [eric_ml_proj1](https://github.com/siri719/eric_ml_proj1)

---

## Project Overview

Robots operating in outdoor and semi-structured environments need to identify obstacles and estimate their distances to support safe navigation.

This project implements a vision-based perception pipeline using YOLOv8 for object detection and the pinhole camera model for distance estimation.

The system is designed to detect three object categories:

- Traffic Cones
- Road Barriers
- Stop Signs

The detection pipeline generates bounding boxes, class labels, confidence scores and estimated object distances.

## Key Features

- **Object Detection:** YOLOv8-based object detection.
- **Distance Estimation:** Estimates object distances using bounding-box dimensions and camera parameters.
- **Image and Video Processing:** Supports images, folders, videos and webcam input.
- **Model Optimization:** ONNX FP32 export and INT8 quantization.
- **Performance Benchmarking:** Measures inference latency, FPS and model size.
- **Interactive Dashboard:** Streamlit dashboard for detection and visualization.
- **Device Selection:** Supports CPU and GPU execution when CUDA is available.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | YOLOv8, PyTorch |
| Computer Vision | OpenCV |
| Model Optimization | ONNX, ONNX Runtime |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Dashboard | Streamlit |
| Testing | Python unittest |
| IDE | PyCharm |

## System Architecture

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
 Non-Maximum Suppression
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
  Streamlit Dashboard
```

## Project Structure

```text
eric_ml_proj1/
│
├── navdet/
├── configs/
├── scripts/
├── weights/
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

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/siri719/eric_ml_proj1.git
cd eric_ml_proj1
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Tests

```bash
python -m unittest discover -s tests
```

### 5. Prepare the Dataset

Install FiftyOne:

```bash
pip install fiftyone
```

Download Open Images V7 annotations:

```bash
python scripts/download_openimages.py --max-samples 600
```

For road barriers, download an appropriately annotated YOLOv8 dataset from Roboflow Universe.

Prepare and validate the combined dataset:

```bash
python scripts/prepare_dataset.py
python scripts/check_dataset.py
```

### 6. Train the Model

```bash
python train.py
```

The default QUICK mode uses YOLOv8n with 512-pixel input resolution, 30 epochs, early stopping and a frozen backbone.

For a shorter test:

```bash
python train.py --epochs 10
```

For a longer training run:

```bash
python train.py --mode full
```

### 7. Validate the Model

```bash
python val.py --split test
```

Evaluation includes precision, recall, F1-score, mAP50, mAP50-95 and a confusion matrix.

### 8. Perform Image Detection

```bash
python predict.py --source path\to\image.jpg
```

For a folder:

```bash
python predict.py --source path\to\folder
```

### 9. Perform Video and Webcam Detection

For video:

```bash
python predict.py --source path\to\video.mp4
```

For webcam:

```bash
python predict.py --source 0
```

### 10. Launch the Dashboard

```bash
streamlit run app.py
```

The dashboard provides Overview, Detection, Distance, Performance and Configuration sections.

### 11. Optimize the Model

```bash
python optimize.py
```

This exports ONNX FP32 and ONNX INT8 models.

### 12. Run Performance Benchmarking

```bash
python benchmark.py
```

For an additional YOLOv8s comparison:

```bash
python benchmark.py --include-yolov8s
```

Benchmark outputs are saved in `results/benchmarks/` and `results/graphs/`.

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

Configured approximate object heights:

| Object | Height |
|---|---:|
| Cone | 0.70 m |
| Barrier | 1.00 m |
| Stop Sign | 0.75 m |

Camera calibration and actual object measurements are required to improve distance accuracy.

## Model Optimization

The project implements two optimization formats:

**ONNX FP32**
- Exports the YOLOv8 model into ONNX format.
- Supports inference through ONNX Runtime.

**ONNX INT8**
- Applies dynamic INT8 quantization.
- Reduces model size.
- Enables comparison of inference speed and model performance.

## Project Development Status

| Component | Status |
|---|---|
| Object detection pipeline | Implemented and tested |
| Distance estimation | Implemented; real-world validation pending |
| ONNX FP32 / INT8 optimization | Implemented and tested |
| CPU performance benchmarking | Completed |
| Streamlit dashboard | Implemented and tested |
| Dedicated three-class model training | Pending |
| GPU benchmarking | Pending |
| Real-world distance validation | Pending |

The current demonstration uses COCO-pretrained YOLOv8 weights on COCO128. These results demonstrate the functionality of the pipeline and are not performance results for the dedicated traffic cone, road barrier and stop sign model.

The planned training dataset combines Open Images V7 annotations for cones and stop signs with a suitable Roboflow Universe road barrier dataset.

## Results Available So Far

The following results were obtained using COCO-pretrained demonstration weights on COCO128 in a CPU-only environment.

| Model | Size (MB) | Mean Latency (ms) | FPS | Precision | Recall | mAP50 |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n PyTorch FP32 | 6.55 | 51.9 | 19.3 | 0.658 | 0.534 | 0.605 |
| YOLOv8n ONNX FP32 | 12.76 | 58.2 | 17.2 | 0.676 | 0.510 | 0.593 |
| YOLOv8n ONNX INT8 | 3.43 | 82.1 | 12.2 | 0.724 | 0.452 | 0.570 |
| YOLOv8s PyTorch FP32 | 22.59 | 126.0 | 7.9 | 0.753 | 0.654 | 0.733 |

INT8 quantization reduced model size but was slower in the tested CPU environment. GPU benchmarking has not yet been performed.

## Testing Performed

- Unit testing of implemented modules.
- Image, folder and video detection pipeline testing.
- Distance estimation pipeline execution.
- ONNX FP32 export and inference.
- ONNX INT8 quantization and inference.
- CPU performance benchmarking.
- Model training and saving workflow test.
- Streamlit application startup and health checks.

## Future Improvements

- Train and evaluate the dedicated three-class detection model.
- Improve camera calibration and distance estimation accuracy.
- Validate distance estimates using real-world measurements.
- Evaluate GPU acceleration.
- Explore TensorRT and OpenVINO deployment.
- Implement object tracking for continuous obstacle monitoring.
- Integrate the perception pipeline with ROS/ROS2 for autonomous robotic navigation.

## Technologies Used

`Python` · `YOLOv8` · `PyTorch` · `OpenCV` · `ONNX` · `ONNX Runtime` · `NumPy` · `Pandas` · `Streamlit` · `Matplotlib`

---

**Manchi Siri Nandana**

[GitHub Profile](https://github.com/siri719)
