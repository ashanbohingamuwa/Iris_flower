from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, List
from contextlib import asynccontextmanager
import numpy as np
import joblib
import logging

# Configure basic logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("iris_api")

# ---------- Pydantic Schemas ----------
class PredictionInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float

class PredictionOutput(BaseModel):
    prediction: str
    confidence: Optional[float] = None

class BatchPredictionInput(BaseModel):
    items: List[PredictionInput]

# ---------- Lifespan: load artifacts on startup ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.model = joblib.load("model.pkl")
        app.state.target_names = joblib.load("target_names.pkl")
        app.state.feature_names = joblib.load("feature_names.pkl")
        app.state.ready = True
        logger.info("Model and metadata loaded successfully.")
    except Exception as e:
        app.state.ready = False
        app.state.load_error = str(e)
        logger.error(f"Failed to load model artifacts: {e}")
    yield
    # Optional cleanup on shutdown
    app.state.model = None

app = FastAPI(
    title="Iris Classifier API",
    description="FastAPI service for Iris species prediction using Logistic Regression",
    version="1.0.0",
    lifespan=lifespan,
)

# ---------- Endpoints ----------
@app.get("/")
def health_check():
    status = "healthy" if getattr(app.state, "ready", False) else "degraded"
    msg = "Iris Classifier API is running"
    if not getattr(app.state, "ready", False):
        msg += " (model not loaded; run train.py first)"
    return {"status": status, "message": msg}

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    if not getattr(app.state, "ready", False):
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded: {getattr(app.state, 'load_error', 'Run train.py to create model.pkl')}",
        )
    try:
        features = np.array([[
            input_data.sepal_length,
            input_data.sepal_width,
            input_data.petal_length,
            input_data.petal_width
        ]])
        model = app.state.model
        target_names = app.state.target_names

        probs = model.predict_proba(features)[0].tolist()
        pred_idx = int(np.argmax(probs))
        prediction = str(target_names[pred_idx])
        confidence = float(max(probs))

        return PredictionOutput(prediction=prediction, confidence=confidence)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def model_info():
    ready = getattr(app.state, "ready", False)
    return {
        "model_type": type(getattr(app.state, "model", None)).__name__ if ready else None,
        "problem_type": "classification",
        "features": getattr(app.state, "feature_names", ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"]).tolist()
                   if ready else ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
        "classes": getattr(app.state, "target_names", ["setosa", "versicolor", "virginica"]).tolist()
                  if ready else ["setosa", "versicolor", "virginica"],
        "ready": ready,
    }

# ----- Bonus: batch prediction -----
@app.post("/predict-batch")
def predict_batch(batch: BatchPredictionInput):
    if not getattr(app.state, "ready", False):
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded: {getattr(app.state, 'load_error', 'Run train.py to create model.pkl')}",
        )
    try:
        arr = np.array([[
            item.sepal_length,
            item.sepal_width,
            item.petal_length,
            item.petal_width
        ] for item in batch.items])
        model = app.state.model
        target_names = app.state.target_names

        probs = model.predict_proba(arr)
        preds = probs.argmax(axis=1)
        out = [
            {"prediction": str(target_names[int(i)]), "confidence": float(probs[row].max())}
            for row, i in enumerate(preds)
        ]
        return {"results": out, "count": len(out)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
