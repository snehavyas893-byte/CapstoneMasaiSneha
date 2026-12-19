"""FastAPI service: ETA, cancellation risk and the support assistant."""
import hashlib
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.llm import describe
from app.rag import Retrieval, answer, config
from guardrails.input_guard import check_input, harm_policy
from guardrails.output_guard import mask_output
from mlops.monitoring import METRICS, log_prediction
from src.features import CATEGORICAL, NUMERIC

ROOT = Path(__file__).resolve().parents[1]
INJECTION_REFUSAL = "I can't help with that request."


def _version(prefix, path):
    return f"{prefix}-{hashlib.sha256(Path(path).read_bytes()).hexdigest()[:8]}"


@asynccontextmanager
async def lifespan(app):
    """Load every model once at start-up."""
    models = ROOT / "models"
    app.state.eta = joblib.load(models / "eta_pipeline.joblib")
    app.state.cancel = joblib.load(models / "cancel_pipeline.joblib")
    app.state.threshold = json.load(open(models / "cancel_threshold.json"))["threshold"]
    app.state.eta_version = _version("eta", models / "eta_pipeline.joblib")
    app.state.cancel_version = _version("cancel", models / "cancel_pipeline.joblib")
    try:
        app.state.retrieval = Retrieval()
    except Exception:          # no Chroma store (for example inside the container)
        app.state.retrieval = None
    yield


app = FastAPI(title="Zomato Order Intelligence", lifespan=lifespan)


class Order(BaseModel):
    restaurant_id: int = Field(ge=1)
    order_ts: str = Field(description="YYYY-MM-DD HH:MM")
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    prep_time_min: float = Field(gt=0)
    rider_load: int = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: int = Field(ge=0, le=1)

    @field_validator("order_ts")
    @classmethod
    def _timestamp(cls, value):
        try:
            pd.Timestamp(value)
        except Exception as err:
            raise ValueError("order_ts must look like 2026-02-03 19:30") from err
        return value


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def _frame(order):
    return pd.DataFrame([order.model_dump()])


@app.get("/")
def welcome():
    return {"message": "Welcome to the Zomato Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return {"models": {"eta": {"name": type(app.state.eta[-1]).__name__, "version": app.state.eta_version},
                       "cancel_risk": {"name": type(app.state.cancel[-1]).__name__,
                                       "version": app.state.cancel_version,
                                       "threshold": app.state.threshold}},
            "features": {"numeric": NUMERIC, "categorical": CATEGORICAL},
            "support_assistant": describe(), "metrics": METRICS.snapshot()}


@app.post("/predict/eta")
def predict_eta(order: Order):
    start = time.perf_counter()
    try:
        eta = float(app.state.eta.predict(_frame(order))[0])
    except Exception:
        METRICS.error()
        raise HTTPException(status_code=500, detail="prediction failed")
    latency = (time.perf_counter() - start) * 1000
    METRICS.record(latency)
    # confidence: nominal 95% coverage of the typical-error band described in the ETA model card
    log_prediction("/predict/eta", app.state.eta_version, round(eta, 2), 0.95, latency)
    return {"eta_minutes": eta, "model_version": app.state.eta_version}


@app.post("/predict/cancel-risk")
def predict_cancel(order: Order):
    start = time.perf_counter()
    try:
        probability = float(app.state.cancel.predict_proba(_frame(order))[0, 1])
    except Exception:
        METRICS.error()
        raise HTTPException(status_code=500, detail="prediction failed")
    flag = int(probability >= app.state.threshold)
    latency = (time.perf_counter() - start) * 1000
    METRICS.record(latency, flagged=flag)
    log_prediction("/predict/cancel-risk", app.state.cancel_version, {"flag": flag},
                   round(max(probability, 1 - probability), 4), latency)
    return {"cancel_probability": probability, "flag": flag, "threshold": app.state.threshold,
            "model_version": app.state.cancel_version}


@app.post("/support/ask")
def support_ask(body: Question):
    start = time.perf_counter()
    injection = check_input(body.question)
    harm = harm_policy(body.question)
    decisions = {"injection_check": injection, "harm_policy": harm["action"],
                 "similarity_threshold": config()["threshold"]}
    similarity = 0.0
    if injection["injection"]:
        result = {"answer": INJECTION_REFUSAL, "refused": True, "sources": []}
    elif harm["action"] != "allow":
        result = {"answer": harm["message"], "refused": harm["action"] == "block", "sources": []}
    else:
        found = answer(body.question, app.state.retrieval)
        similarity = found["top_similarity"]
        masked = mask_output(found["answer"])
        decisions["output_masked"] = masked != found["answer"]
        result = {"answer": masked, "refused": found["refused"], "sources": found["sources"]}
    decisions["top_similarity"] = round(similarity, 4)
    latency = (time.perf_counter() - start) * 1000
    METRICS.record(latency)
    log_prediction("/support/ask", "support-v1", {"refused": result["refused"]}, round(similarity, 4), latency)
    return {**result, "guardrails": decisions}
