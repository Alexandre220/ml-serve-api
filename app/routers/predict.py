from fastapi import APIRouter

from app.model import model_service, MODEL_VERSION
from app.schemas import PredictionRequest, PredictionResponse

router = APIRouter(prefix="/predict", tags=["prediction"])


@router.post("", response_model=PredictionResponse)
def predict(request: PredictionRequest) -> PredictionResponse:
    pred, proba = model_service.predict(request.features)
    return PredictionResponse(prediction=pred, probability=proba, model_version=MODEL_VERSION)
