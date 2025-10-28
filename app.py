
import io
import os
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
import cv2
import streamlit as st

def load_image(upload):
    if upload is None:
        return None
    if isinstance(upload, (str, Path)) and os.path.exists(upload):
        img = Image.open(upload).convert("RGB")
    else:
        img = Image.open(upload).convert("RGB")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

def to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def draw_label(img, text, org=(10, 30)):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.rectangle(img, (org[0]-5, org[1]-25), (org[0]+len(text)*11, org[1]+8), (0,0,0), -1)
    cv2.putText(img, text, org, font, 0.7, (255,255,255), 2, cv2.LINE_AA)

def hog_detect(img_bgr, conf_thresh=0.0):
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    img = img_bgr.copy()
    (rects, weights) = hog.detectMultiScale(img, winStride=(4, 4), padding=(8, 8), scale=1.05)
    pick = []
    for (x, y, w, h), score in zip(rects, weights):
        if score >= conf_thresh:
            pick.append((x, y, w, h))
    for (x, y, w, h) in pick:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return img, len(pick)

def yolo_detect(img_bgr, model_name="yolov8n.pt", conf=0.4):
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise RuntimeError("Ultralytics not installed. Run 'pip install ultralytics'.") from e
    model = YOLO(model_name)
    results = model.predict(img_bgr, conf=conf, verbose=False)
    img = img_bgr.copy()
    count = 0
    for r in results:
        for b in r.boxes:
            cls = int(b.cls[0].item())
            if cls == 0:
                count += 1
                x1, y1, x2, y2 = map(lambda v: int(v.item()), b.xyxy[0])
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    return img, count

st.set_page_config(page_title="People Counter", page_icon="🧮", layout="wide")
st.title("🧮 People Counter")
st.write("Upload a photo and let the app count how many people it detects. Choose **YOLO (accurate, requires internet for first run)** or **OpenCV HOG (offline, quick)**.")

colA, colB = st.columns([1,1])
with colA:
    method = st.selectbox("Detection method", ["YOLO (accurate)", "OpenCV HOG (offline)"])
    conf = st.slider("Confidence threshold", 0.0, 1.0, 0.4, 0.05)
    uploaded = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
    use_sample = st.checkbox("Use sample image (Team.jpeg) if present", value=True)
    sample_path = Path("/mnt/data/Team.jpeg")
    run_btn = st.button("Run detection", type="primary")

with colB:
    st.info("Tips:\n- YOLO is usually more accurate for crowded scenes.\n- HOG is fully offline but may miss seated/occluded people.\n- Use the confidence slider to adjust sensitivity.")

if run_btn:
    img_bgr = None
    if uploaded is not None:
        img_bgr = load_image(uploaded)
    elif use_sample and sample_path.exists():
        img_bgr = load_image(str(sample_path))

    if img_bgr is None:
        st.error("Please upload an image or enable the sample image option.")
        st.stop()

    if method.startswith("YOLO"):
        try:
            out_img, count = yolo_detect(img_bgr, conf=conf)
        except Exception as e:
            st.warning(f"YOLO path failed: {e}\nFalling back to OpenCV HOG…")
            out_img, count = hog_detect(img_bgr, conf_thresh=0.0)
    else:
        out_img, count = hog_detect(img_bgr, conf_thresh=0.0)

    draw_label(out_img, f"People detected: {count}")
    st.subheader(f"People detected: **{count}**")
    st.image(to_pil(out_img), caption="Detections", use_column_width=True)

    out_bytes = io.BytesIO()
    to_pil(out_img).save(out_bytes, format="PNG")
    st.download_button("Download annotated image", out_bytes.getvalue(), file_name="people_count_result.png", mime="image/png")

st.caption("Built with Streamlit, OpenCV, and (optionally) Ultralytics YOLOv8.")
