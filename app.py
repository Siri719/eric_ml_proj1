"""Robotics navigation dashboard.   Run:  streamlit run app.py"""
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

from navdet.detector import Detector, draw
from navdet.device import cuda_available, device_name
from navdet.distance import Camera, DistanceEstimator, load_object_sizes
from navdet.models import ROOT, list_models

st.set_page_config(page_title="Nav Detection Dashboard", page_icon="🤖", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.2rem}
div[data-testid="stMetric"]{background:#141b30;border:1px solid #24304f;border-radius:10px;padding:10px 14px}
h1,h2,h3{letter-spacing:.3px}
.tag{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.8rem;background:#0f3d4c;color:#7fe3ff}
.warn{display:inline-block;padding:2px 10px;border-radius:12px;font-size:.8rem;background:#4a3510;color:#ffcf70}
</style>""", unsafe_allow_html=True)

ss = st.session_state
ss.setdefault("stats", {"fps": None, "n": 0, "avg_dist": None, "latency": None})
ss.setdefault("sizes", load_object_sizes())

# ---------------- sidebar: model / device / thresholds ----------------
models = list_models()
with st.sidebar:
    st.title("🤖 NavDetect")
    if not models:
        st.error("No model weights found in weights/. See README (train, or place yolov8n.pt in weights/pretrained/).")
        st.stop()
    label = st.selectbox("Detection model", list(models))
    info = models[label]
    dev_opts = ["auto", "cpu"] + (["cuda"] if cuda_available() else [])
    device = st.selectbox("Device", dev_opts, help="ONNX models always run on CPU here")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
    iou = st.slider("NMS IoU threshold", 0.1, 0.9, 0.45, 0.05)
    imgsz = st.select_slider("Image resolution", [320, 416, 512, 640], value=512,
                             help="ONNX models use the size they were exported with")
    st.caption(f"GPU: {device_name() if cuda_available() else 'not available'}")

cam = Camera.from_yaml()
with st.sidebar:
    st.subheader("Camera")
    mode = st.radio("Intrinsics", ["Focal length (px)", "Horizontal FOV (deg)"],
                    index=0 if cam.focal_length_px else 1)
    if mode.startswith("Focal"):
        cam.focal_length_px = st.number_input("Focal length (px)", 100.0, 8000.0, float(cam.focal_length_px or 900.0))
        cam.calibration_width = st.number_input("Measured at image width (px)", 160, 7680, int(cam.calibration_width))
    else:
        cam.focal_length_px = None
        cam.hfov_deg = st.number_input("HFOV (deg)", 20.0, 170.0, float(cam.hfov_deg or 70.0))
    if not cam.calibrated:
        st.markdown('<span class="warn">camera not calibrated - distances are rough</span>', unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def load_detector(path, dev, size):
    return Detector(path, dev, size)


try:
    det = load_detector(info["path"], device, imgsz)
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()
det.conf, det.iou = conf, iou
det.estimator = DistanceEstimator(cam, ss["sizes"])


def update_stats(dets, lat):
    d = [x["distance_m"] for x in dets if x["distance_m"] is not None]
    ss["stats"] = {"fps": 1 / lat, "n": len(dets), "avg_dist": float(np.mean(d)) if d else None, "latency": lat * 1000}


def table(dets):
    return pd.DataFrame([{"Object": d["name"], "Confidence": round(d["conf"], 2),
                          "Distance (m)": None if d["distance_m"] is None else round(d["distance_m"], 2),
                          "Method": d["method"] or "-", "Partial": d["partial"]} for d in dets])


tabs = st.tabs(["Overview", "Detection", "Distance", "Performance", "Configuration"])

# ---------------- Detection ----------------
with tabs[1]:
    src = st.radio("Input", ["Image", "Video", "Webcam snapshot"], horizontal=True)
    if src in ("Image", "Webcam snapshot"):
        f = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp", "webp"]) if src == "Image" \
            else st.camera_input("Take a picture")
        if f is not None:
            img = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st.error("Could not read this image.")
            else:
                det.detect(img)                              # warm-up so the FPS shown is realistic
                dets, lat = det.detect(img)
                update_stats(dets, lat)
                a, b = st.columns(2)
                a.subheader("Original"); a.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), width="stretch")
                b.subheader("Annotated"); b.image(cv2.cvtColor(draw(img, dets, 1 / lat), cv2.COLOR_BGR2RGB), width="stretch")
                m = st.columns(3)
                m[0].metric("FPS", f"{1 / lat:.1f}"); m[1].metric("Latency", f"{lat * 1000:.0f} ms"); m[2].metric("Objects", len(dets))
                ss["last_dets"] = dets
                st.dataframe(table(dets), width="stretch") if dets else st.info("No objects detected at this threshold.")
    else:
        f = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
        stride = st.number_input("Process every Nth frame", 1, 10, 2)
        if f is not None and st.button("Run detection"):
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix)
            tmp.write(f.getvalue()); tmp.close()
            cap = cv2.VideoCapture(tmp.name)
            if not cap.isOpened():
                st.error("Could not open this video.")
            else:
                w, h = int(cap.get(3)), int(cap.get(4))
                outp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
                vw = cv2.VideoWriter(outp, cv2.VideoWriter_fourcc(*"mp4v"), (cap.get(5) or 25) / stride, (w, h))
                total = int(cap.get(7)) or 1
                view, fps_box, bar = st.empty(), st.empty(), st.progress(0.0)
                i = n = 0
                t0 = time.perf_counter()
                all_d = []
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    i += 1
                    if (i - 1) % stride:
                        continue
                    dets, lat = det.detect(frame)
                    out = draw(frame, dets, 1 / lat)
                    vw.write(out); n += 1; all_d += dets
                    update_stats(dets, lat)
                    view.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), width="stretch")
                    fps_box.metric("FPS (current / average)", f"{1 / lat:.1f} / {n / (time.perf_counter() - t0):.1f}")
                    bar.progress(min(i / total, 1.0))
                vw.release(); cap.release()
                st.success(f"Processed {n} frames, {len(all_d)} detections.")
                ss["last_dets"] = all_d[-20:]
                with open(outp, "rb") as fh:
                    st.download_button("Download annotated video", fh.read(), "annotated.mp4", "video/mp4")

# ---------------- Distance ----------------
with tabs[2]:
    st.subheader("Distance estimation  Z = f × H / h")
    last = ss.get("last_dets")
    if last:
        st.dataframe(table(last), width="stretch")
    else:
        st.info("Run a detection first.")
    st.write("**Camera configuration in use**")
    st.json({"focal_length_px": cam.focal_length_px, "calibration_width": cam.calibration_width,
             "hfov_deg": cam.hfov_deg if not cam.focal_length_px else None, "calibrated": cam.calibrated})
    st.write("**Object sizes (m)**"); st.json(ss["sizes"])
    st.caption("Partial objects (box touching the image border) use the other axis, or no distance if both are cut. "
               "Estimates are only as good as the calibration and the assumed real object sizes.")

# ---------------- Performance ----------------
with tabs[3]:
    csv = ROOT / "results" / "benchmarks" / "benchmark_results.csv"
    st.write(f"**CPU/GPU:** {device_name() if cuda_available() else 'CPU only (no CUDA GPU detected)'}")
    mp = Path(info["path"])
    st.write(f"**Selected model size:** {mp.stat().st_size / 1e6:.2f} MB" + (f" · **last latency:** {ss['stats']['latency']:.0f} ms" if ss["stats"]["latency"] else ""))
    if csv.exists():
        df = pd.read_csv(csv)
        st.dataframe(df, width="stretch")
        for g, cap in (("fps_comparison", "FPS"), ("latency_comparison", "Latency"), ("model_size_comparison", "Model size"),
                       ("before_after_optimization", "Before vs after optimization")):
            gp = ROOT / "results" / "graphs" / f"{g}.png"
            if gp.exists():
                st.image(str(gp), caption=cap, width="stretch")
        sm = ROOT / "results" / "benchmarks" / "benchmark_summary.md"
        if sm.exists():
            with st.expander("Benchmark summary"):
                st.markdown(sm.read_text())
    else:
        st.info("No benchmark yet. Run:  python benchmark.py")

# ---------------- Configuration ----------------
with tabs[4]:
    st.subheader("Object dimensions (metres)")
    df = pd.DataFrame(ss["sizes"]).T.reset_index().rename(columns={"index": "class"})
    ed = st.data_editor(df, hide_index=True, width="stretch")
    ss["sizes"] = {r["class"]: {"height": float(r["height"]), "width": float(r["width"]), "use": r["use"]} for _, r in ed.iterrows()}
    st.caption("Changes apply to this session. Edit configs/objects.yaml to make them permanent. "
               "Camera, confidence, resolution and device settings are in the sidebar (configs/camera.yaml for permanent camera values).")

# ---------------- Overview (filled last so it shows the latest run) ----------------
with tabs[0]:
    st.title("Object Detection & Distance Estimation for Robotics Navigation")
    ok = info["trained"]
    st.markdown(f'<span class="tag">System ready</span> &nbsp; ' +
                ('<span class="tag">3-class task model</span>' if ok else
                 '<span class="warn">COCO demo weights: detects stop signs, NOT cones/barriers</span>'), unsafe_allow_html=True)
    s = ss["stats"]
    c = st.columns(6)
    c[0].metric("Project", "NavDetect")
    c[1].metric("Model", label.split(" (")[0])
    c[2].metric("Device", det.device if det.device != "0" else "GPU")
    c[3].metric("Current FPS", "-" if s["fps"] is None else f"{s['fps']:.1f}")
    c[4].metric("Objects detected", s["n"])
    c[5].metric("Avg distance", "-" if s["avg_dist"] is None else f"{s['avg_dist']:.2f} m")
    if det.device_note:
        st.info(det.device_note)
    st.caption("Distances are ESTIMATES from the pinhole model Z = f·H/h using calibrated focal length and assumed object sizes; "
               "they are not ground-truth measurements.")

