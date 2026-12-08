from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "credit_scoring_pipeline.joblib"
app = FastAPI(title="Credit Scoring POC API", version="1.0.0")
model = None

class CreditApplication(BaseModel):
    age: int = Field(ge=18, le=100)
    annual_income: float = Field(gt=0, le=2_000_000)
    loan_amount: float = Field(gt=0, le=2_000_000)
    employment_years: float = Field(ge=0, le=70)
    debt_to_income: float = Field(ge=0, le=1)
    credit_history_years: float = Field(ge=0, le=80)
    previous_defaults: int = Field(ge=0, le=10)
    employment_type: Literal["employed", "self_employed", "contract"]
    home_ownership: Literal["rent", "mortgage", "own"]

def get_model():
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail="Model not trained. Run: python src/train.py")
        model = joblib.load(MODEL_PATH)
    return model

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}

@app.post("/predict")
def predict(application: CreditApplication):
    mdl = get_model()
    row = pd.DataFrame([application.model_dump()])
    probability = float(mdl.predict_proba(row)[0, 1])
    threshold = 0.5
    return {"default_probability": round(probability, 4),
            "risk_class": "high" if probability >= threshold else "lower",
            "threshold": threshold,
            "notice": "Educational POC only; not a real credit decision."}

@app.post("/predict/batch")
def predict_batch(applications: list[CreditApplication]):
    if not applications:
        raise HTTPException(status_code=400, detail="At least one application is required")
    if len(applications) > 500:
        raise HTTPException(status_code=413, detail="Maximum batch size is 500")
    mdl = get_model()
    frame = pd.DataFrame([a.model_dump() for a in applications])
    probs = mdl.predict_proba(frame)[:, 1]
    return {"predictions": [
        {"default_probability": round(float(p), 4),
         "risk_class": "high" if p >= 0.5 else "lower"} for p in probs
    ]}
