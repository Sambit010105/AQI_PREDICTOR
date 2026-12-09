"""FastAPI backend for the AQI category classifier."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / ".aqi_python_packages"))

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = ROOT / "outputs" / "aqi_april_run" / "aqi_category_model.joblib"
FEATURES = ["PM2.5", "PM10", "NO2", "NH3", "CO", "SO2", "O3"]

app = FastAPI(
    title="Siliguri AQI Category API",
    description=(
        "Classifies the AQI category from same-hour pollutant measurements. "
        "This April 2025 Siliguri pilot does not forecast future AQI."
    ),
    version="1.0.0",
)

model = None
model_load_error: str | None = None
try:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
    model = joblib.load(MODEL_PATH)
except Exception as exc:  # surfaced through /health and /predict
    model_load_error = str(exc)


class PollutantReadings(BaseModel):
    pm25: float = Field(alias="PM2.5", ge=0, description="PM2.5 concentration")
    pm10: float = Field(alias="PM10", ge=0, description="PM10 concentration")
    no2: float = Field(alias="NO2", ge=0, description="Nitrogen dioxide")
    nh3: float = Field(alias="NH3", ge=0, description="Ammonia")
    co: float = Field(alias="CO", ge=0, description="Carbon monoxide")
    so2: float = Field(alias="SO2", ge=0, description="Sulphur dioxide")
    o3: float = Field(alias="O3", ge=0, description="Ozone")

    model_config = {"populate_by_name": True}


@app.get("/health")
def health() -> dict[str, str | bool]:
    return {
        "status": "ok" if model is not None else "model_unavailable",
        "model_loaded": model is not None,
        "model_scope": "Siliguri, April 2025; same-hour AQI category classification",
        "error": model_load_error or "",
    }


@app.post("/predict")
def predict(readings: PollutantReadings) -> dict[str, str | float]:
    if model is None:
        raise HTTPException(status_code=503, detail=f"Model unavailable: {model_load_error}")

    row = {
        "PM2.5": readings.pm25,
        "PM10": readings.pm10,
        "NO2": readings.no2,
        "NH3": readings.nh3,
        "CO": readings.co,
        "SO2": readings.so2,
        "O3": readings.o3,
    }
    try:
        frame = pd.DataFrame([[row[name] for name in FEATURES]], columns=FEATURES)
        category = str(model.predict(frame)[0])
        probabilities = model.predict_proba(frame)[0]
        confidence = float(max(probabilities))
        return {
            "predicted_category": category,
            "confidence": round(confidence, 4),
            "model_scope": "Siliguri, April 2025; same-hour classification",
            "note": "This is a project model output, not an official CPCB reading or a future forecast.",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
