"""
app/main.py
-----------
FastAPI application for the MedLandmark landmark detection API.

Loads YOLO and MedSAM models once at startup, then serves predictions
at POST /api/predict. Accepts image uploads in JPG, PNG, DICOM or NPZ format.
"""

import base64
import io
import logging
import tempfile
import os
import numpy as np
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .inference import load_models, predict, load_image
from .models import PredictionResponse

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Helpers ───────────────────────────────────────────────────────────────────

def masks_to_response(predictions: dict, image) -> dict:
    """
    Convert raw mask dict from predict() into a JSON-serialisable
    structure matching PredictionResponse.
    """
    landmarks = {}
    for label, mask in predictions.items():
        ys, xs = np.where(mask > 0)
        if len(xs):
            landmarks[label] = [int(xs.mean()), int(ys.mean())]
        else:
            landmarks[label] = None

    # Encode annotated image as base64 for frontend display
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode()

    return {
        "landmarks": landmarks,
        "annotated_image_base64": img_b64,
        "statistics": {
            "total_detected":  len([v for v in landmarks.values() if v]),
            "mean_confidence": 0.0,   # placeholder — confidence not yet tracked through pipeline
        }
    }

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="MedLandmark API",
    description="Automated anatomical landmark detection for pelvic radiographs",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this to your frontend domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model state ───────────────────────────────────────────────────────────────

# Holds loaded models between requests — populated at startup, never reloaded
_models = None


@app.on_event("startup")
async def startup():
    """Load ML models into memory when the server starts."""
    global _models
    logger.info("Loading models...")
    try:
        _models = load_models()
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise   # crash on startup rather than serve broken predictions


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "name":    "MedLandmark API",
        "version": "1.0.0",
        "docs":    "/docs",
    }


@app.get("/api/health")
async def health():
    return {
        "status":        "healthy" if _models is not None else "models not loaded",
        "models_loaded": _models is not None,
        "timestamp":     datetime.utcnow().isoformat(),
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_landmarks(file: UploadFile = File(...)):
    """
    Detect anatomical landmarks in an uploaded x-ray.

    Accepts: JPG, PNG, DICOM (.dcm), NPZ
    Returns: landmark masks, annotated image, and detection statistics
    """
    if _models is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # Validate file extension — DICOM files often arrive as application/octet-stream
    # so we check the filename rather than content_type
    filename  = file.filename or ""
    extension = Path(filename).suffix.lower()

    allowed = {".jpg", ".jpeg", ".png", ".dcm", ".npz"}
    if extension not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{extension}'. Allowed: {allowed}"
        )

    try:
        # Write upload to a temp file so load_image() can read it by path
        # (PIL and pydicom both need a file path, not a byte stream)
        contents = await file.read()

        with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        logger.info(f"Processing {filename} ({len(contents) / 1024:.0f} KB)")
        start = datetime.utcnow()

        # Load image once — reused by both predict() and masks_to_response()
        image  = load_image(tmp_path)
        result = predict(
            image_path = tmp_path,
            models     = _models,
        )

        elapsed = (datetime.utcnow() - start).total_seconds()
        logger.info(f"Completed in {elapsed:.2f}s — {len(result)} landmarks detected")

        response = masks_to_response(result, image)
        response["metadata"] = {
            "filename":               filename,
            "inference_time_seconds": round(elapsed, 2),
            "timestamp":              datetime.utcnow().isoformat(),
        }
        return response

    except Exception as e:
        logger.error(f"Prediction failed for {filename}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Always clean up the temp file
        if "tmp_path" in locals() and os.path.exists(tmp_path):
            os.unlink(tmp_path)