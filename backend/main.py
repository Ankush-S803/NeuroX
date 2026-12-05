"""FastAPI backend.

Run from the project root:
    uvicorn backend.main:app --port 8000

Endpoints:
    GET  /health   -> is the server up and are the models loaded?
    POST /predict  -> upload an image, get MRI check + class + confidence + Grad-CAM

EDUCATIONAL PROJECT - NOT FOR MEDICAL DIAGNOSIS.
"""
import base64
import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from src.predict import Predictor

DISCLAIMER = "Educational project only. Not a medical device and not for diagnosis."

app = FastAPI(title="Brain MRI Tumor Classifier (educational)", description=DISCLAIMER)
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


@app.get("/health")
def health():
    try:
        get_predictor()
        return {"status": "ok", "models_loaded": True}
    except FileNotFoundError as e:
        return {"status": "error", "models_loaded": False, "detail": f"missing file: {e.filename}"}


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
