"""
app/models.py
-------------
Pydantic response models for the MedLandmark API.
Defines the structure of data returned by /api/predict.
"""

from pydantic import BaseModel
from typing import Dict, Optional


class DetectionStatistics(BaseModel):
    total_detected: int
    mean_confidence: float


class RequestMetadata(BaseModel):
    filename: str
    inference_time_seconds: float
    timestamp: str


class PredictionResponse(BaseModel):
    landmarks: Dict[str, list]        # {label: [x, y] centroid coordinates}
    annotated_image_base64: str       # PNG encoded as base64 for frontend display
    statistics: DetectionStatistics
    metadata: RequestMetadata