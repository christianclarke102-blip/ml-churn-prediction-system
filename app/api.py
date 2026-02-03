from typing import Dict, Any
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.schema import get_feature_names

MODEL_PATH = "models/churn_model.joblib"

app = FastAPI(title="Churn Prediction API", version="1.0")

# Load once at startup
model = joblib.load(MODEL_PATH)
FEATURES = get_feature_names()

class ChurnRequest(BaseModel):
    features: Dict[str, Any]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/features")
def features():
    return {"features": FEATURES}

@app.post("/predict")
def predict(req: ChurnRequest):
    # Fill missing features with 0
    row = {f: 0 for f in FEATURES}
    row.update(req.features)

    # Force correct column order
    X = pd.DataFrame([row], columns=FEATURES)

    prob = float(model.predict_proba(X)[:, 1][0])
    pred = int(prob >= 0.5)

    return {"churn_probability": prob, "churn_prediction": pred}
