"""Request/response contracts for the API — this is what makes FastAPI
self-documenting (auto Swagger docs at /docs)."""
from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ..., description="Feature vector matching the model's expected input order.",
        examples=[[5.1, 3.5, 1.4, 0.2]],
    )


class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    model_version: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
