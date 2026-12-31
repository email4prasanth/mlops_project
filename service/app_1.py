"""txn-risk-scorer inference service: starter skeleton.

Use it, change it completely, or start from scratch. The API contract is in ~/kit/README.md.
Run it on the host while you develop (from this folder):

    MODEL_DIR=~/kit/models/1.0.0 ~/venv/bin/uvicorn app:app --host 0.0.0.0 --port 8080
"""

import os

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel

MODEL_DIR = os.environ.get("MODEL_DIR", "/models/current")  # folder with model.onnx and model_card.json

app = FastAPI(title="txn-risk-scorer")

# TODO: load the model at startup. Verify its SHA-256 against model_card.json
#       and refuse to start if they do not match.


class Instance(BaseModel):
    # TODO: the 8 features from the model card, with their types and valid ranges.
    #       Unknown fields must be rejected.
    pass


class PredictRequest(BaseModel):
    instances: list[Instance]  # TODO: 1 to 64 instances


@app.get("/healthz")
def healthz():
    # TODO: 200 only when the model is loaded and verified
    return JSONResponse({"status": "not implemented"}, status_code=501)


@app.get("/v1/model")
def model_info():
    # TODO: {"model_name": ..., "model_version": ..., "sha256": ...}
    return JSONResponse({"status": "not implemented"}, status_code=501)


@app.post("/v1/predict")
def predict(body: PredictRequest):
    # TODO: build the input in model-card feature order as float32, run the model, and return
    #       {"model_name": ..., "model_version": ..., "predictions": [{"label": ..., "risk_score": ...}]}
    return JSONResponse({"status": "not implemented"}, status_code=501)


@app.get("/metrics")
def metrics():
    # TODO: Prometheus metrics (prometheus_client is installed in ~/venv)
    return JSONResponse({"status": "not implemented"}, status_code=501)
