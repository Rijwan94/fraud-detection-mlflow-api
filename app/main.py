from __future__ import annotations

import json
import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import sklearn
from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fraud_api")

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

state: dict = {}
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    expected_key = os.getenv("API_KEY", "dev-secret-key-change-me")
    if api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header",
        )
    if not secrets.compare_digest(api_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid X-API-Key header",
        )
    return api_key


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = MODELS_DIR / "fraud_rf.pkl"
    meta_path = MODELS_DIR / "model_meta.json"
    if not (model_path.exists() and meta_path.exists()):
        raise RuntimeError("Missing artifacts in models/. Run `python train.py` first.")
    state["model"] = joblib.load(model_path)
    state["meta"] = json.loads(meta_path.read_text(encoding="utf-8"))
    logger.info(
        "Loaded fraud model (%s, sklearn=%s)",
        state["meta"]["model_name"],
        sklearn.__version__,
    )
    yield
    state.clear()


app = FastAPI(
    title="Credit Card Fraud Scoring API",
    description=(
        "Real-time fraud risk scoring API using a chronological, leak-free "
        "**RandomForest** (`PR-AUC = 0.8059`) with 3-tier business risk routing "
        "(`APPROVE / OTP_CHECK / BLOCK`)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    logger.info(
        "%s %s -> %d (%.2f ms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


class ScoreRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "features": {
                    "Time": 151029.0,
                    "V1": -3.818214,
                    "V2": 2.551338,
                    "V3": -4.759158,
                    "V4": 1.636967,
                    "V5": -1.1679,
                    "V6": -1.678413,
                    "V7": -3.144732,
                    "V8": 1.245106,
                    "V9": -1.692541,
                    "V10": -4.759931,
                    "V11": 3.642257,
                    "V12": -4.165202,
                    "V13": 0.70307,
                    "V14": -7.624316,
                    "V15": -1.498012,
                    "V16": -4.079992,
                    "V17": -6.717177,
                    "V18": -1.88755,
                    "V19": 1.356748,
                    "V20": 0.164453,
                    "V21": 0.837685,
                    "V22": 0.761712,
                    "V23": -0.417694,
                    "V24": -0.469712,
                    "V25": -0.225934,
                    "V26": 0.586415,
                    "V27": -0.348107,
                    "V28": 0.087777,
                    "Amount": 10.7,
                    "hour_of_day": 17.0,
                }
            }
        }
    )

    features: dict[str, float] = Field(
        ...,
        description="31 features matching models/model_meta.json (Time, V1..V28, Amount, hour_of_day).",
    )


class ScoreResponse(BaseModel):
    fraud_probability: float
    risk_tier: str
    is_fraud_alert: bool
    sklearn_version: str


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    return RedirectResponse(url="/docs")


@app.get("/health")
def health() -> dict:
    meta = state.get("meta", {})
    return {
        "status": "ok",
        "model_loaded": "model" in state,
        "model_name": meta.get("model_name"),
        "sklearn_version": sklearn.__version__,
        "trained_sklearn_version": meta.get("sklearn_version"),
        "thresholds": meta.get("thresholds"),
    }


@app.post(
    "/score",
    response_model=ScoreResponse,
    summary="Score a card transaction for fraud risk",
    description=(
        "Returns a real-time **fraud risk probability** and a bank **action tier**:\n\n"
        "- **`APPROVE`** (`< 0.10`): Low risk — approve instantly.\n"
        "- **`OTP_CHECK`** (`0.10 – 0.29`): Medium risk — send cheap SMS/OTP verification (catches **58/74 = 78%** of fraud with only 11 false alarms).\n"
        "- **`BLOCK`** (`>= 0.30`): High risk — hard block (**96% precision**, only 2 false blocks out of 56,672 normal txns).\n\n"
        "**Demo API Key:** Click **Authorize** (top right) and enter `dev-secret-key-change-me`."
    ),
)
def score(
    payload: ScoreRequest,
    _api_key: str = Depends(verify_api_key),
) -> ScoreResponse:
    meta = state["meta"]
    expected_cols: list[str] = meta["feature_columns"]
    missing = [c for c in expected_cols if c not in payload.features]
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"Missing required features ({len(missing)}): {missing[:5]}",
        )

    X = np.array([[float(payload.features[c]) for c in expected_cols]], dtype=float)
    prob = float(state["model"].predict_proba(X)[0, 1])

    otp_t = float(meta["thresholds"]["otp_check"])
    block_t = float(meta["thresholds"]["block"])
    if prob >= block_t:
        tier = "BLOCK"
    elif prob >= otp_t:
        tier = "OTP_CHECK"
    else:
        tier = "APPROVE"

    return ScoreResponse(
        fraud_probability=round(prob, 4),
        risk_tier=tier,
        is_fraud_alert=tier != "APPROVE",
        sklearn_version=sklearn.__version__,
    )
