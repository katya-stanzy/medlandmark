"""
app/main.py
-----------
FastAPI application for the MedLandmark landmark detection API.

Loads YOLO and MedSAM models once at startup, then serves predictions
at POST /api/predict. Accepts image uploads in JPG, PNG, or DICOM format.

Request flow
------------
    Upload  ->  preprocess_image()     (resize + normalise -> 1024x1024 RGB)
            ->  predict()              (YOLO -> SAM, receives the PIL Image)
            ->  masks_to_response()    (reuses the same PIL Image for the overlay)
            ->  PredictionResponse

The PIL Image is preprocessed once and passed through all three steps,
avoiding redundant file reads and ensuring every component works in the
same 1024x1024 coordinate space.
"""

import base64
import io
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from .inference import load_models, predict, visualise
from .models import PredictionResponse
from .preprocess_inference import SUPPORTED_EXTENSIONS, preprocess_image

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def masks_to_response(predictions: dict, image: Image.Image) -> dict:
    """
    Convert the raw mask dict from predict() into a JSON-serialisable
    structure matching PredictionResponse.

    Calls visualise() so the returned base64 image shows the mask overlays,
    not just the plain preprocessed image.
    """
    # Convert dict to array format for frontend
    landmarks = []
    for label, mask in predictions.items():
        ys, xs = np.where(mask > 0)
        if len(xs) > 0:
            landmarks.append({
                "label": label,
                "x": int(xs.mean()),
                "y": int(ys.mean()),
                "confidence": 0.95  # Default confidence (YOLO doesn't provide per-landmark confidence after SAM)
            })

    # Annotate the image with mask overlays before encoding
    annotated = visualise(image, predictions)

    buffered = io.BytesIO()
    annotated.save(buffered, format="PNG")
    img_b64 = base64.b64encode(buffered.getvalue()).decode()

    # Calculate statistics
    total_detected = len(landmarks)
    mean_confidence = sum(lm["confidence"] for lm in landmarks) / total_detected if total_detected > 0 else 0.0

    return {
        "landmarks": landmarks,  # Now it's an array!
        "annotated_image_base64": img_b64,
        "statistics": {
            "total_detected": total_detected,
            "detection_rate": f"{total_detected}/77",  # Add this for consistency
            "mean_confidence": round(mean_confidence, 2),
        },
    }


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="MedLandmark API",
    description="Automated anatomical landmark detection for pelvic radiographs",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000",  # React dev server
                    "http://127.0.0.1:3000",
                    "https://medlandmark.hip-joint-reaction-force.com",
                    "https://app.hip-joint-reaction-force.com"
                    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model state ───────────────────────────────────────────────────────────────

# Populated once at startup; never reloaded between requests
_models = None


@app.on_event("startup")
async def startup():
    """Load ML models into memory when the server starts."""
    global _models
    logger.info("Loading models ...")
    try:
        _models = load_models()
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise   # crash at startup rather than silently serve broken predictions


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
    Detect anatomical landmarks in an uploaded X-ray.

    Accepted formats: JPG, JPEG, PNG, DICOM (.dcm)

    Returns landmark masks (as centroids), an annotated base64 image,
    and basic detection statistics.
    """
    if _models is None:
        raise HTTPException(status_code=503, detail="Models not loaded")

    # Validate extension — DICOM files often arrive as application/octet-stream
    # so we check the filename rather than content_type
    filename  = file.filename or ""
    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{extension}'. "
                f"Accepted: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )

    tmp_path = None
    try:
        contents = await file.read()
        logger.info(f"Received {filename} ({len(contents) / 1024:.0f} KB)")

        # Write to a temp file — PIL and pydicom both need a file path
        with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        start = datetime.utcnow()

        # ── Preprocess once ───────────────────────────────────────────────────
        # Produces a 1024x1024 RGB PIL Image normalised identically to training.
        # This single object is passed to both predict() and masks_to_response().
        logger.info("Preprocessing image ...")
        image = preprocess_image(tmp_path)
        logger.info(f"  Preprocessed to {image.size[0]}x{image.size[1]} px ({image.mode})")

        # ── YOLO -> SAM ───────────────────────────────────────────────────────
        # predict() receives the PIL Image directly; no second file read occurs.
        predictions, image = predict(models=_models, image=image)

        elapsed = (datetime.utcnow() - start).total_seconds()
        logger.info(f"Completed in {elapsed:.2f}s — {len(predictions)} landmarks detected")

        response = masks_to_response(predictions, image)
        response["metadata"] = {
            "filename":               filename,
            "inference_time_seconds": round(elapsed, 2),
            "timestamp":              datetime.utcnow().isoformat(),
        }
        return response

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Prediction failed for {filename}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)