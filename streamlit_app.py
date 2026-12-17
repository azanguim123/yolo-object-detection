import time

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

from src.utils import DEFAULT_CLASSES, class_ids, count_objects, fps

MODEL_PATH = "yolov8n.pt"

st.set_page_config(page_title="YOLO AI App", layout="wide")
st.title("🚗 YOLO AI Detection Platform")


@st.cache_resource
def load_model(path: str = MODEL_PATH):
    """Load the model once per server process instead of on every interaction."""
    return YOLO(path)


model = load_model()
all_names = list(model.names.values())  # the 80 COCO classes, with the model's exact spelling

# -----------------------
# SIDEBAR
# -----------------------
st.sidebar.header("⚙️ Settings")
selected = st.sidebar.multiselect(
    "Objects to detect (empty = all 80 classes)",
    all_names,
    default=list(DEFAULT_CLASSES),
)
confidence = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.25, 0.05)
mode = st.sidebar.radio("Mode", ["Image", "Webcam (local only)"])

classes = class_ids(model.names, selected)


def detect(frame):
    start = time.perf_counter()
    result = model(frame, classes=classes, conf=confidence, verbose=False)[0]
    return result, fps(time.perf_counter() - start)


# -----------------------
# IMAGE MODE
# -----------------------
if mode == "Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        file_bytes = np.frombuffer(uploaded_file.read(), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            st.error("Could not read this image.")
            st.stop()

        result, current_fps = detect(image)
        counts = count_objects(result)

        col1, col2 = st.columns([2, 1])
        with col1:
            st.image(result.plot(), channels="BGR", use_container_width=True)
        with col2:
            st.subheader("📊 Object count")
            if counts:
                for label, count in counts.items():
                    st.metric(label, count)
            else:
                st.info("No selected object detected.")
            st.subheader("⚡ Performance")
            st.write(f"Inference: {1000 / current_fps:.0f} ms ({current_fps:.1f} FPS)" if current_fps else "-")

# -----------------------
# WEBCAM MODE
# -----------------------
else:
    st.caption(
        "Uses the camera of the machine running Streamlit, so it only works when the app runs locally."
    )
    run = st.toggle("▶️ Run webcam")
    frame_slot = st.empty()
    stats_slot = st.empty()

    if run:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            st.error("No camera found.")
        try:
            # Switching the toggle off reruns the script, which ends this loop.
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    st.warning("Camera stream ended.")
                    break
                result, current_fps = detect(frame)
                frame_slot.image(result.plot(), channels="BGR")
                stats_slot.write(f"{count_objects(result)} · {current_fps:.1f} FPS")
        finally:
            cap.release()
