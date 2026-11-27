from datetime import datetime
from pydantic import BaseModel, Field

class TopPrediction(BaseModel):
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)

class PredictionResponse(BaseModel):
    id: int
    original_filename: str
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    top_three: list[TopPrediction]
    model_name: str
    processing_time_ms: float
    timestamp: datetime

class BatchPredictionItem(BaseModel):
    filename: str
    success: bool
    prediction: PredictionResponse | None = None
    error: str | None = None

class BatchPredictionResponse(BaseModel):
    results: list[BatchPredictionItem]
    successful: int
    failed: int

class PredictionPage(BaseModel):
    items: list[PredictionResponse]
    total: int
    offset: int
    limit: int
