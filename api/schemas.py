from pydantic import BaseModel, Field
from typing import List, Optional


class PredictRequest(BaseModel):
    pixels: List[float] = Field(..., description="Flattened 28x28 grayscale pixels, length 784, typically 0..1")


class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    probs: Optional[List[float]] = None
