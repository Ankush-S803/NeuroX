"""Streamlit user interface. Talks to the FastAPI backend.

Run (with the backend already running):
    streamlit run app/streamlit_app.py
Set API_URL if the backend is not on http://localhost:8000.
"""
import base64
import io
import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st
from PIL import Image

API_URL = os.environ.get("API_URL", "http://localhost:8000")
RESULTS = Path(__file__).resolve().parent.parent / "results"
IMG_WIDTH = 320          # medium-sized images
LOW_CONFIDENCE = 0.70    # below this, the UI warns that the model is unsure

CLASS_INFO = {
    "glioma": ("Glioma", "A tumor that starts in the glial (supporting) cells of the brain."),
    "meningioma": ("Meningioma", "A tumor of the meninges, the membranes that cover the brain."),
    "pituitary": ("Pituitary tumor", "A tumor of the pituitary gland at the base of the brain."),
    "notumor": ("No tumor", "The model sees no tumor in this slice."),
}

# Colours (colour-blind-checked palette, dark theme). Status colours always
# come with an icon and a text label, never colour alone.
BLUE, GRAY = "#338ced", "#4a4f57"
GOOD, WARNING, CRITICAL = "#0aac23", "#fbb315", "#dc3c3d"

st.set_page_config(page_title="Brain MRI Tumor Classifier", page_icon="🧠", layout="wide")

# ---------------------------------------------------------------- styling
st.markdown(f"""
<style>
  .block-container {{ padding-top: 2rem; max-width: 1200px; }}
  .hero h1 {{ font-size: 2.2rem; margin: 0 0 .25rem 0; }}
  .hero p  {{ opacity: .75; margin: 0 0 .75rem 0; }}
  .pill {{ display: inline-block; padding: 2px 10px; margin: 0 6px 6px 0; border-radius: 999px;
           font-size: .8rem; border: 1px solid rgba(255,255,255,.18); opacity: .9; }}
  .disclaimer {{ border-left: 4px solid {WARNING}; background: rgba(251,179,21,.08);
                 padding: .6rem 1rem; border-radius: 6px; margin: .5rem 0 1.2rem 0; font-size: .92rem; }}
  .card {{ background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.10);
           border-radius: 14px; padding: 1.2rem 1.4rem; }}
  .result {{ border-left: 6px solid var(--accent); }}
  .result .label {{ font-size: .85rem; text-transform: uppercase; letter-spacing: .08em; opacity: .7; }}
  .result .headline {{ font-size: 2.1rem; font-weight: 700; margin: .1rem 0 .3rem 0; }}
  .result .desc {{ opacity: .8; margin-bottom: .8rem; }}
  .conf-num {{ font-size: 2.6rem; font-weight: 700; line-height: 1; }}
  .track {{ height: 12px; border-radius: 6px; background: rgba(255,255,255,.10); overflow: hidden; }}
  .fill  {{ height: 100%; border-radius: 6px; }}
  .chip {{ display: inline-block; margin-top: .8rem; padding: 4px 12px; border-radius: 8px;
           font-size: .88rem; border: 1px solid; }}
  .prob-row {{ display: grid; grid-template-columns: 110px 1fr 56px; align-items: center;
               gap: 10px; margin: 10px 0; font-size: .95rem; }}
  .prob-row .bar {{ height: 14px; border-radius: 4px; }}
  .prob-row .val {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .muted {{ opacity: .65; font-size: .85rem; }}
  .img-title {{ font-weight: 600; margin-bottom: .4rem; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
def html(block):
    """Show custom HTML. Lines are stripped first: in Markdown, a blank or
    indented line would turn the rest of the block into a code block."""
    st.markdown(" ".join(line.strip() for line in block.splitlines()), unsafe_allow_html=True)


@st.cache_data(ttl=30)
def backend_ok():
    try:
        return requests.get(f"{API_URL}/health", timeout=5).json().get("models_loaded", False)
    except requests.RequestException:
        return False


@st.cache_data
def test_metrics():
    """Real test-set numbers from the training run (results/ folder), if present."""
    path = RESULTS / "model_comparison.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    row = df[df["model"] == "DenseNet-121"]
    return None if row.empty else row.iloc[0]


def probability_bars(probs, predicted):
    """Horizontal bars, highest first; the predicted class is highlighted."""
    rows = ""
    for cls, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        color = BLUE if cls == predicted else GRAY
        weight = "700" if cls == predicted else "400"
        rows += (f'<div class="prob-row"><span style="font-weight:{weight}">{CLASS_INFO[cls][0]}</span>'
                 f'<div class="track"><div class="bar" style="width:{p * 100:.1f}%;background:{color}"></div></div>'
                 f'<span class="val" style="font-weight:{weight}">{p * 100:.1f}%</span></div>')
    return rows


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### How it works")
    st.markdown("1. **MRI check** – a denoising autoencoder rebuilds the image; "
                "a high error means it does not look like a brain MRI.\n"
                "2. **Classification** – DenseNet-121 predicts one of 4 classes.\n"
                "3. **Explanation** – Grad-CAM shows which regions drove the prediction.")
    m = test_metrics()
    if m is not None:
        st.markdown("### Model performance")
        st.caption(f"DenseNet-121 on {int(m['test_images'])} unseen test images")
        c1, c2 = st.columns(2)
        c1.metric("Accuracy", f"{m['accuracy'] * 100:.1f}%")
        c2.metric("Macro F1", f"{m['f1_macro'] * 100:.1f}%")
    st.markdown("### Backend")
    if backend_ok():
        st.markdown(f"<span style='color:{GOOD}'>●</span> Connected, models loaded", unsafe_allow_html=True)
    else:
        st.markdown(f"<span style='color:{CRITICAL}'>●</span> Not reachable at `{API_URL}`", unsafe_allow_html=True)
        st.caption("Start it with: `uvicorn backend.main:app --port 8000`")

# ---------------------------------------------------------------- header
html("""
<div class="hero">
  <h1>🧠 Brain MRI Tumor Classifier</h1>
  <p>Upload a brain MRI slice to get a prediction, a confidence score and a heatmap of what the model looked at.</p>
  <span class="pill">DenseNet-121</span><span class="pill">Grad-CAM</span>
  <span class="pill">Autoencoder MRI check</span><span class="pill">4 classes</span>
</div>
<div class="disclaimer">⚠️ <b>Educational project — not for medical diagnosis.</b>
Predictions can be wrong. Do not use this for any health decision.</div>
""")

uploaded = st.file_uploader("Upload an MRI image (JPG / PNG)", type=["jpg", "jpeg", "png", "bmp"])
if uploaded is None:
    st.info("👆 Choose an image to start. Test images from the dataset's *Testing* folder work best.")
    st.stop()

# ---------------------------------------------------------------- call the API
image_bytes = uploaded.getvalue()
with st.spinner("Analysing the image..."):
    try:
        resp = requests.post(f"{API_URL}/predict",
                             files={"file": (uploaded.name, image_bytes, uploaded.type)}, timeout=120)
    except requests.ConnectionError:
        st.error(f"Cannot reach the backend at {API_URL}. Start it with: uvicorn backend.main:app --port 8000")
        st.stop()
if resp.status_code != 200:
    st.error(resp.json().get("detail", "Request failed."))
    st.stop()
result = resp.json()

# ---------------------------------------------------------------- not an MRI
if not result["is_mri"]:
    left, right = st.columns([1, 2], gap="large")
    left.image(image_bytes, width=IMG_WIDTH, caption="Uploaded image")
    with right:
        html(f"""
    <div class="card result" style="--accent:{CRITICAL}">
      <div class="label">MRI check</div>
      <div class="headline">⛔ Not a brain MRI</div>
      <div class="desc">The autoencoder could not rebuild this image well, so it does not look like the
      MRI scans the model was trained on. No tumor prediction was made.</div>
      <div class="muted">Reconstruction error {result['reconstruction_error']:.4f} &gt;
      threshold {result['threshold']:.4f}</div>
    </div>""")
    st.stop()

# ---------------------------------------------------------------- result card
pred, conf = result["prediction"], result["confidence"]
name, description = CLASS_INFO[pred]
if pred == "notumor":
    accent, icon, label = GOOD, "✅", "No tumor detected"
else:
    accent, icon, label = CRITICAL, "⚠️", "Tumor detected"
runner_up = sorted(result["probabilities"].items(), key=lambda kv: -kv[1])[1]
unsure = ""
if conf < LOW_CONFIDENCE:
    unsure = (f'<div class="chip" style="border-color:{WARNING};color:{WARNING}">⚠ Low confidence — '
              f'the model is unsure between {name} and {CLASS_INFO[runner_up[0]][0]} '
              f'({runner_up[1] * 100:.1f}%)</div>')

html(f"""
<div class="card result" style="--accent:{accent}">
  <div style="display:grid;grid-template-columns:1.6fr 1fr;gap:2rem;align-items:center">
    <div>
      <div class="label">{icon} {label}</div>
      <div class="headline">{name}</div>
      <div class="desc">{description}</div>
      {unsure}
    </div>
    <div>
      <div class="label">Confidence</div>
      <div class="conf-num">{conf * 100:.1f}%</div>
      <div class="track" style="margin-top:.6rem"><div class="fill" style="width:{conf * 100:.1f}%;background:{accent}"></div></div>
    </div>
  </div>
</div>
""")
st.write("")

# ---------------------------------------------------------------- images + probabilities
heatmap = Image.open(io.BytesIO(base64.b64decode(result["heatmap_png_base64"])))
c1, c2, c3 = st.columns([1, 1, 1.15], gap="large")
with c1:
    st.markdown('<div class="img-title">Uploaded MRI</div>', unsafe_allow_html=True)
    st.image(image_bytes, width=IMG_WIDTH)
with c2:
    st.markdown('<div class="img-title">Grad-CAM heatmap</div>', unsafe_allow_html=True)
    st.image(heatmap, width=IMG_WIDTH)
    st.markdown('<div class="muted">Brighter = region that influenced the prediction more.</div>',
                unsafe_allow_html=True)
with c3:
    st.markdown(f'<div class="card"><div class="img-title">Class probabilities</div>'
                f'{probability_bars(result["probabilities"], pred)}</div>', unsafe_allow_html=True)

with st.expander("Technical details"):
    st.markdown(f"- MRI check passed: reconstruction error **{result['reconstruction_error']:.4f}** "
                f"≤ threshold **{result['threshold']:.4f}** (95th percentile of validation MRIs)\n"
                f"- Classifier: DenseNet-121 (ImageNet-pretrained, fine-tuned on 4 classes)\n"
                f"- Heatmap: Grad-CAM on the last dense block\n"
                f"- Low-confidence warning shown below {LOW_CONFIDENCE * 100:.0f}% (a display rule, not a medical threshold)")
    st.code(json.dumps({k: v for k, v in result.items() if k != "heatmap_png_base64"}, indent=2), language="json")
st.caption(result["disclaimer"])
