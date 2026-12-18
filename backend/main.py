"""FastAPI backend + website.

Run from the project root:
    uvicorn backend.main:app --port 8000

Pages:
    GET  /          landing page            (web/index.html)
    GET  /analyze   upload-and-analyze page (web/analyze.html)
API:
    GET  /health     is the server up and are the models loaded?
    GET  /api/stats  real test-set results from the results/ folder
    POST /predict    upload an image -> MRI check + class + confidence + Grad-CAM

EDUCATIONAL PROJECT - NOT FOR MEDICAL DIAGNOSIS.
"""
import base64
import csv
import io
import json

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src import config
from src.predict import Predictor

DISCLAIMER = "Educational project only. Not a medical device and not for diagnosis."
WEB_DIR = config.ROOT / "web"

app = FastAPI(title="Brain MRI Tumor Classifier (educational)", description=DISCLAIMER)
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
predictor = None  # loaded once, on the first request


def get_predictor():
    global predictor
    if predictor is None:
        predictor = Predictor()
    return predictor


def to_base64_png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- pages
@app.get("/", include_in_schema=False)
def landing_page():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/analyze", include_in_schema=False)
def analyze_page():
    return FileResponse(WEB_DIR / "analyze.html")


# ---------------------------------------------------------------- API
@app.get("/health")
def health():
    try:
        get_predictor()
        return {"status": "ok", "models_loaded": True}
    except FileNotFoundError as e:
        return {"status": "error", "models_loaded": False, "detail": f"missing file: {e.filename}"}


@app.get("/api/stats")
def stats():
    """Numbers shown on the website, read from the saved training results (never typed by hand)."""
    out = {}
    comparison = config.RESULTS_DIR / "model_comparison.csv"
    if comparison.exists():
        with open(comparison) as f:
            out["models"] = [{k: (v if k == "model" else float(v)) for k, v in row.items()}
                             for row in csv.DictReader(f)]
    metrics = config.RESULTS_DIR / "metrics_densenet.json"
    if metrics.exists():
        per_class = json.load(open(metrics))["per_class"]
        out["densenet_recall"] = {c: per_class[c]["recall"] for c in config.CLASSES}
    gate = config.RESULTS_DIR / "autoencoder.json"
    if gate.exists():
        g = json.load(open(gate))
        out["mri_check"] = {"test_mri_accept_rate": g["test_mri_accept_rate"],
                            "reject_rate": {k: v["reject_rate"] for k, v in g["ood"].items()}}
    return out


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The file is not a readable image.")

    result = get_predictor().predict(image)
    result["disclaimer"] = DISCLAIMER
    if result["is_mri"]:
        result["heatmap_png_base64"] = to_base64_png(result.pop("heatmap"))
    else:
        result["message"] = ("This does not look like a brain MRI (reconstruction error above "
                             "threshold), so no tumor prediction was made.")
    return result
