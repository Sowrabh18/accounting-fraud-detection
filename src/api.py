import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.features import ALL_FEATURES

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/model.pkl"))

app = FastAPI(title="Accounting Fraud Detection API")
model = joblib.load(MODEL_PATH)


class Company(BaseModel):
    features: dict[str, float | None]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(company: Company):
    for name in company.features:
        if name not in ALL_FEATURES:
            raise HTTPException(status_code=422, detail=f"Unknown feature: {name}")

    row = pd.DataFrame([company.features])
    row = row.reindex(columns=ALL_FEATURES)
    row = row.astype(float)

    score = model.predict_proba(row)[0, 1]
    return {"fraud_score": round(float(score), 4)}