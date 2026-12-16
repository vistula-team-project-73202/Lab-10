"""FastAPI inference service: /predict (POST) and /health (GET)."""
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.monitoring import log_request
from app.preprocess import InputError, validate_and_prepare

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "model.joblib"
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs ONCE at startup, not on every request
    state["model"] = joblib.load(MODEL_PATH)
    yield
    state.clear()


app = FastAPI(title="MNIST inference service", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: Any  # validated manually so we can return clear 400 errors


@app.exception_handler(RequestValidationError)
async def bad_request_handler(request: Request, exc: RequestValidationError):
    # FastAPI uses 422 by default; the lab asks for 400
    return JSONResponse(status_code=400, content={"detail": "Malformed request: body must be JSON with an 'image' field"})


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in state}


@app.post("/predict")
def predict(req: PredictRequest):
    start = time.perf_counter()
    try:
        x = validate_and_prepare(req.image)
    except InputError as e:
        raise HTTPException(status_code=400, detail=str(e))

    probs = state["model"].predict_proba(x)[0]
    prediction = int(probs.argmax())
    confidence = float(probs.max())
    latency_ms = (time.perf_counter() - start) * 1000

    log_request(x, prediction, confidence, latency_ms)
    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": [float(p) for p in probs],
        "latency_ms": latency_ms,
    }