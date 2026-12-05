"""Streamlit user interface. Talks to the FastAPI backend.

Run (with the backend already running):
    streamlit run app/streamlit_app.py
Set API_URL if the backend is not on http://localhost:8000.
"""
import base64
import io
import os

import pandas as pd
import requests
import streamlit as st
from PIL import Image

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Brain MRI Tumor Classifier", page_icon="🧠", layout="wide")
st.title("Brain MRI Tumor Classifier")
st.warning("**Educational project — not for medical diagnosis.** "
           "Predictions can be wrong. Do not use this for any health decision.")
st.write("Upload a brain MRI slice. The app first checks that the image looks like an MRI "
         "(denoising autoencoder), then predicts one of 4 classes with DenseNet-121 "
         "and shows a Grad-CAM heatmap of the regions that influenced the prediction.")

uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png", "bmp"])
if uploaded is None:
    st.stop()

image_bytes = uploaded.getvalue()
left, right = st.columns(2)
left.image(image_bytes, caption="Uploaded image", use_container_width=True)

with st.spinner("Analysing..."):
    try:
        resp = requests.post(f"{API_URL}/predict",
                             files={"file": (uploaded.name, image_bytes, uploaded.type)}, timeout=120)
    except requests.ConnectionError:
        st.error(f"Cannot reach the backend at {API_URL}. Start it with: uvicorn backend.main:app")
        st.stop()

if resp.status_code != 200:
    st.error(resp.json().get("detail", "Request failed."))
    st.stop()
result = resp.json()

if not result["is_mri"]:
    right.error(result["message"])
    right.caption(f"Reconstruction error {result['reconstruction_error']:.4f} "
                  f"> threshold {result['threshold']:.4f}")
    st.stop()

heatmap = Image.open(io.BytesIO(base64.b64decode(result["heatmap_png_base64"])))
right.image(heatmap, caption="Grad-CAM heatmap (brighter = more influence)", use_container_width=True)

st.subheader(f"Prediction: {result['prediction']}")
st.metric("Confidence", f"{result['confidence'] * 100:.1f}%")
probs = pd.DataFrame({"class": list(result["probabilities"]),
                      "probability": list(result["probabilities"].values())}).set_index("class")
st.bar_chart(probs)
st.dataframe(probs.style.format("{:.3f}"))
st.caption(f"MRI check passed: reconstruction error {result['reconstruction_error']:.4f} "
           f"≤ threshold {result['threshold']:.4f}. {result['disclaimer']}")
