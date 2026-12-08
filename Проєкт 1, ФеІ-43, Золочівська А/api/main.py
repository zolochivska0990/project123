"""FastAPI application exposing model training and inference endpoints."""
import logging
from fastapi import FastAPI, HTTPException
from .model_service import ModelService, ModelNotReadyError
from .schemas import (TrainRequest, TrainResponse, PropertyFeatures,
    PredictResponse, BatchPredictRequest, BatchPredictResponse,
    HealthResponse, ModelInfoResponse)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)
app = FastAPI(title="Real Estate Price Forecast API", version="1.0.0",
              description="RandomForest regression microservice")
app.state.model_service = ModelService()

@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    service = app.state.model_service
    return HealthResponse(status="ok", model_available=service.pipeline is not None)

@app.post("/train", response_model=TrainResponse)
def train(request: TrainRequest) -> TrainResponse:
    try:
        meta = app.state.model_service.train(request.test_size, request.n_estimators, request.random_state)
        return TrainResponse(status="trained", trained_at=meta["trained_at"],
            model_type=meta["model_type"], metrics=meta["metrics"], features=meta["features"])
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Training rejected: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Training failed")
        raise HTTPException(status_code=500, detail="Training failed. Check service logs.") from exc

@app.post("/predict", response_model=PredictResponse)
def predict(property: PropertyFeatures) -> PredictResponse:
    try:
        value = app.state.model_service.predict([property.model_dump()])[0]
        return PredictResponse(predicted_price=value, model_type="RandomForestRegressor")
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed. Check service logs.") from exc

@app.post("/predict/batch", response_model=BatchPredictResponse)
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    try:
        values = app.state.model_service.predict([p.model_dump() for p in request.properties])
        return BatchPredictResponse(predictions=[
            PredictResponse(predicted_price=v, model_type="RandomForestRegressor") for v in values
        ], count=len(values))
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Batch prediction failed. Check service logs.") from exc

@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(**app.state.model_service.info())
