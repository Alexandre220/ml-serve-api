"""Entry point.

Run locally:
    uvicorn app.main:app --reload

Docs:
    http://localhost:8000/docs
"""
from fastapi import FastAPI

from app.model import model_service
from app.routers import predict
from app.schemas import HealthResponse

app = FastAPI(
    title="ML Serving API",
    description="Portfolio template: FastAPI wrapping a trained model as a versioned, "
    "documented, testable prediction endpoint.",
    version="0.1.0",
)

app.include_router(predict.router)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=model_service.model is not None)
