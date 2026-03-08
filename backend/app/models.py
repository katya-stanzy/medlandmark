"""
app/models.py
-------------
Pydantic response models for the MedLandmark API.
Defines the structure of data returned by /api/predict.
"""

from pydantic import BaseModel
from typing import Dict, List, Optional


class DetectionStatistics(BaseModel):
    total_detected: int
    mean_confidence: float


class RequestMetadata(BaseModel):
    filename: str
    inference_time_seconds: float
    timestamp: str


class Landmark(BaseModel):
    """Individual landmark with coordinates and confidence"""
    label: str
    x: int
    y: int
    confidence: float

class PredictionResponse(BaseModel):
    """Response model for landmark prediction endpoint"""
    landmarks: List[Landmark]
    annotated_image_base64: str
    statistics: dict
    metadata: Optional[dict] = None