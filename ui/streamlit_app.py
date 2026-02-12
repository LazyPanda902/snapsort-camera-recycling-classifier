"""
SnapSort: Camera Snapshot Only
Author: Ali Bidhendi

No upload mode.
No WebRTC / no av.
Just camera -> snapshot -> prediction.

Run:
python3 -m streamlit run ui/streamlit_app.py
"""

import os
import sys
from datetime import datetime

import streamlit as st
from PIL import Image

# Make imports work even if Streamlit changes working directory
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from snapsort_core.model import load_model
from snapsort_core.predict import predict_image


st.set_page_config(page_title="SnapSort Camera", layout="centered")
st.title("SnapSort: Camera-Only Recycling Classifier")
st.caption("By Ali Bidhendi")

@st.cache_resource
def get_assets():
    return load_model()

model, preprocess, categories = get_assets()

if "history" not in st.session_state:
    st.session_state.history = []

col1, col2 = st.columns(2)
with col1:
    clear_btn = st.button("Clear history")
with col2:
    st.write("")

if clear_btn:
    st.session_state.history = []

st.info("Click the camera button, take a photo, then SnapSort will classify it.")

photo = st.camera_input("Open camera and take a photo")

if photo:
    img = Image.open(photo).convert("RGB")
    st.image(img, use_container_width=True)

    mapped_bin, conf, imagenet_label = predict_image(img, model, preprocess, categories)

    st.subheader("Result")
    st.write(f"Predicted bin: {mapped_bin}")
    st.write(f"Confidence: {conf:.3f}")
    st.write(f"Model top label (ImageNet): {imagenet_label}")

    if st.button("Save result"):
        st.session_state.history.insert(0, {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "bin": mapped_bin,
            "confidence": round(conf, 3),
            "raw_label": imagenet_label
        })

st.subheader("History (latest 10)")
st.write(st.session_state.history[:10])

