"""Pydantic request and response schemas."""
from typing import Any
from pydantic import BaseModel, Field, ConfigDict

class TrainRequest(BaseModel):
    test_size: float = Field(default=0.2, gt=0.05, lt=0.5)
    n_estimators: int = Field(default=250, ge=10, le=1500)
    random_state: int = Field(default=42, ge=0)

class TrainingMetrics(BaseModel):
    mae: float
    rmse: float
    r2: float
    train_rows: int
    test_rows: int

class TrainResponse(BaseModel):
    status: str
    trained_at: str
    model_type: str
    metrics: TrainingMetrics
    features: list[str]

class PropertyFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    area_sqm: float = Field(gt=0, le=2000)
    bedrooms: int = Field(ge=0, le=20)
    bathrooms: float = Field(ge=0, le=20)
    city: str = Field(min_length=1, max_length=100)
    property_type: str = Field(min_length=1, max_length=50)
    building_age: float = Field(ge=0, le=300)
    distance_center_km: float = Field(ge=0, le=500)
    floor: int = Field(ge=0, le=200)

class PredictResponse(BaseModel):
    predicted_price: float
    currency: str = "dataset currency units"
    model_type: str

class BatchPredictRequest(BaseModel):
    properties: list[PropertyFeatures] = Field(min_length=1, max_length=500)

class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    count: int

class HealthResponse(BaseModel):
    status: str
    model_available: bool

class ModelInfoResponse(BaseModel):
    model_available: bool
    model_type: str
    features: list[str]
    configuration: dict[str, Any]
    training_metadata: dict[str, Any] | None = None
