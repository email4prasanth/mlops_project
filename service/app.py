# Step- 1 update library
import os
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field
from local_inference import ROOT, load_model, predict

# Step 12 — Import Prometheus libraries
import time
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)

# Step-2 Configure model directory
MODEL_DIR = Path(
    os.environ.get(
        "MODEL_DIR",
        ROOT / "models" / "1.0.0"
    )
)  # folder with model.onnx and model_card.json

# Step 13 — Define metrics
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Total number of HTTP requests",
    ["method", "endpoint", "status_code"]
)

HTTP_REQUEST_DURATION = Histogram(
    "http_request_duration_seconds",
    "HTTP request processing duration in seconds",
    ["method", "endpoint"],
    buckets=(
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.2,
        0.3,
        0.5,
        1.0,
        2.0,
        5.0
    )
)

MODEL_PREDICTIONS = Counter(
    "model_predictions_total",
    "Total number of predictions grouped by label",
    ["label"]
)

# Initialize prediction counters
MODEL_PREDICTIONS.labels(label="0")
MODEL_PREDICTIONS.labels(label="1")

# Step -3 Implement Pydantic validation- Define the input schema

class Instance(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False
    )

    account_age_days: int = Field(ge=0, le=20000)

    txn_count_24h: int = Field(ge=0, le=10000)

    inbound_amount_24h: float = Field(
        ge=0,
        le=1000000000
    )

    outbound_amount_24h: float = Field(
        ge=0,
        le=1000000000
    )

    pct_outbound_within_1h: float = Field(
        ge=0,
        le=1
    )

    unique_counterparties_7d: int = Field(
        ge=0,
        le=10000
    )

    night_txn_ratio: float = Field(
        ge=0,
        le=1
    )

    kyc_tier: int = Field(ge=0, le=2)

# Step -4 Implement Pydantic validation- Define the batch request schema
class PredictRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True
    )

    instances: list[Instance] = Field(
        min_length=1,
        max_length=64
    )
# Step-5 Implement Pydantic validation- Define response schemas
class Prediction(BaseModel):
    label: int = Field(ge=0, le=1)
    risk_score: float = Field(ge=0, le=1)


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    predictions: list[Prediction]

# Step-6 Implement application startup — Load the model using lifespan
@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Starting application")

    session, model_card = load_model(MODEL_DIR)

    app.state.session = session
    app.state.model_card = model_card

    print("Model loaded successfully")
    print("Model version:", model_card["model_version"])

    yield

    print("Shutting down application")

    del app.state.session
    del app.state.model_card

# Step-7 Implement application startup — Create the FastAPI application
app = FastAPI(
    title="Transaction Risk Scorer",
    description="Bank transaction risk prediction service",
    version="1.0.0",
    lifespan=lifespan
)

# Step 14 Implement FastAPI middleware — Add middleware 
@app.middleware("http")
async def monitor_requests(request: Request, call_next):

    if request.url.path == "/metrics":
        return await call_next(request)

    start_time = time.perf_counter()

    status_code = 500

    try:
        response = await call_next(request)
        request_id = request.headers.get("X-Request-ID")

        if request_id:
            response.headers["X-Request-ID"] = request_id

        status_code = response.status_code

        return response

    finally:
        duration = time.perf_counter() - start_time

        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")

        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=str(status_code)
        ).inc()

        HTTP_REQUEST_DURATION.labels(
            method=request.method,
            endpoint=endpoint
        ).observe(duration)


# Step-8 Implement application startup — Handle invalid requests
@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError
):
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {
                    "location": list(error["loc"]),
                    "message": error["msg"]
                }
                for error in exc.errors()
            ]
        }
    )
# Step -9 Implement REST API endpoints - Health endpoint
@app.get("/healthz")
def healthz(request: Request):

    if getattr(request.app.state, "session", None) is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unhealthy"}
        )

    return {"status": "healthy"}

# Step 10 Implement REST API endpoints — Model information endpoint
@app.get("/v1/model")
def model_info(request: Request):

    model_card = request.app.state.model_card

    return {
        "model_name": model_card["model_name"],
        "model_version": model_card["model_version"],
        "sha256": model_card["artifact"]["sha256"]
    }

# Step 11 Implement REST API endpoints — Prediction endpoint
@app.post(
    "/v1/predict",
    response_model=PredictResponse
)
def predict_endpoint(
    body: PredictRequest,
    request: Request
):

    session = request.app.state.session
    model_card = request.app.state.model_card

    instances = [
        instance.model_dump()
        for instance in body.instances
    ]

    labels, risk_scores = predict(
        session,
        model_card,
        instances
    )

    predictions = [
        Prediction(
            label=int(label),
            risk_score=float(score)
        )
        for label, score in zip(
            labels,
            risk_scores,
            strict=True
        )
    ]

    # Step 15 — Count each prediction in the batch by its label.
    for prediction in predictions:
        MODEL_PREDICTIONS.labels(label=str(prediction.label)).inc()

    return PredictResponse(
        model_name=model_card["model_name"],
        model_version=model_card["model_version"],
        predictions=predictions
    )



@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST
        }
    )

