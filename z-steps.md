# Local ONNX inference, FastAPI serving and Prometheus metrics

Use this guide in PowerShell from the **mlops_project** folder. See [Model and validation concepts](z-understanding.md) for the reasoning behind each step and the [interview brief](README.md) for the requirements.

**Finished golden validation?** Continue with [Step 7](#7-serve-predictions-with-fastapi) to build the API or [Step 8](#8-run-and-test-the-local-api) to test it. The Python blocks are reference implementations for you to type or adapt.

| Step | Checkpoint |
| --- | --- |
| 1. Environment | Python 3.12 imports all dependencies |
| 2. Inspect the kit | Identify the eight inputs and two outputs |
| 3. Refactor inference | Import the functions without running predictions |
| 4. Test inference | Check sample scores and exercise the checksum failure path |
| 5. Implement golden validation | Compare every label and score with the expected values |
| 6. Verify all versions | Each version passes its own 127 cases |
| 7. FastAPI and Pydantic | Load the model once per worker and validate requests |
| 8. Local API tests | Check health, identity, predictions, invalid input and version switching |
| [9. Prometheus instrumentation](#9-instrument-fastapi-with-prometheus) | Measure HTTP traffic, latency and predictions |
| [10. Local metrics tests](#10-test-prometheus-instrumentation-locally) | Verify counter changes for valid and invalid batches |
| [11. Interview endpoint validation](#11-validate-the-running-api) | Run functional and load checks, then inspect the JSON report |
| [12. Docker image](#12-package-the-service-with-docker) | Review the build context and image |
| [13. Container testing](#13-test-the-docker-container) | Validate the mounted baseline |
| [14. Release gate](#14-build-the-release-gate) | Score both candidates without switching the live model |
| [15. Deployment](#15-automate-deployment-and-rollback) | Gate, switch, validate and recover |
| [16. Deployment tests](#16-demonstrate-safe-deployment) | Prove blocking and rollback before promotion |
| [17. Prometheus server](#17-configure-the-prometheus-server) | Scrape both targets and verify prediction metrics |

## 1. Prepare the environment

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
uv --version
uv python list --only-installed
```

Create the environment only if it does not already exist.

```powershell
uv venv --python 3.12 .venv
```

Activate it in each new terminal. In VS Code, select the same interpreter under **Python: Select Interpreter**.

```powershell
.\.venv\Scripts\Activate.ps1
python --version
python -c "import sys; print(sys.executable)"
```

Expect Python 3.12.x and a path ending in `.venv\Scripts\python.exe`. Install the supplied service dependencies and scikit-learn for the later release gate.

```powershell
uv pip install -r .\service\requirements.txt
uv pip install scikit-learn
uv pip list
python -c "import fastapi, pydantic, uvicorn, onnxruntime, numpy, prometheus_client, sklearn; print('Imports OK')"
```

## 2. Inspect the kit

Keep the supplied models, data, policy, checksums and endpoint checker unchanged. Work on your own Python files in the project root.

```powershell
Get-Content .\models\1.0.0\model_card.json
Get-Content .\data\sample_request.json
Get-Content .\models\1.0.0\golden.jsonl -TotalCount 1
Get-Content .\release_policy.json
```

Find `artifact.sha256`, `input.feature_order` and both output names in the card. Compare the two sample accounts with the single `instance` and `expected` pair in a golden record.

## 3. Refactor local_inference.py

Before refactoring, run `python local_inference.py --version 1.0.0` and keep the output for comparison. Replace the old top-level execution code with the following three blocks **in order**. Keep only one copy of each function.

### A. Verify the model before loading it

```python
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
VERSIONS = ("1.0.0", "1.1.0", "1.2.0")


def calculate_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(model_dir: Path):
    card = json.loads((model_dir / "model_card.json").read_text(encoding="utf-8"))
    path = model_dir / "model.onnx"
    if card["model_version"] != model_dir.name:
        raise ValueError(f"Unexpected model version in {model_dir}")
    if calculate_sha256(path) != card["artifact"]["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session, card
```

The version check assumes the supplied directory layout. If you later mount a model at a fixed path such as `/models/current`, pass the expected version separately.

### B. Turn account records into predictions

```python
def predict(session, model_card, instances):
    spec = model_card["input"]
    ordered = sorted(spec["feature_order"], key=lambda field: field["index"])
    names = [field["name"] for field in ordered]
    features = np.array(
        [[row[name] for name in names] for row in instances],
        dtype=np.float32,
    )
    labels, probabilities = session.run(
        ["label", "probabilities"], {spec["tensor_name"]: features}
    )
    return labels, probabilities[:, 1]
```

For the sample request, inspect `features.shape` and `features.dtype` in the debugger. Expect `(2, 8)` and `float32`. This helper assumes valid kit inputs. The later API will validate untrusted requests.

### C. Keep command-line behavior inside main

```python
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=VERSIONS, default="1.0.0")
    args = parser.parse_args()

    session, card = load_model(ROOT / "models" / args.version)
    sample = ROOT / "data" / "sample_request.json"
    request = json.loads(sample.read_text(encoding="utf-8"))
    labels, scores = predict(session, card, request["instances"])

    print("Model version:", card["model_version"])
    print("Labels:", labels)
    print("Risk scores:", scores.round(4))


if __name__ == "__main__":
    main()
```

## 4. Test local inference

```powershell
python -c "import local_inference; print('Import OK')"
python local_inference.py --version 1.0.0
python local_inference.py --version 1.1.0
python local_inference.py --version 1.2.0
```

The import should print only `Import OK`. The [README](README.md) gives these expected sample results for **1.0.0**. Other versions can produce different scores.

```text
Model version: 1.0.0
Labels: [0 1]
Risk scores: [0.0254 0.9204]
```

Check the baseline hash independently. PowerShell compares these hex strings case-insensitively.

```powershell
$card = Get-Content .\models\1.0.0\model_card.json -Raw | ConvertFrom-Json
(Get-FileHash .\models\1.0.0\model.onnx -Algorithm SHA256).Hash -eq $card.artifact.sha256
```

Expect `True`. To test a mismatch without editing any files, temporarily substitute a bad hash in a separate Python process.

```powershell
@'
from unittest.mock import patch
import local_inference as m

with patch.object(m, "calculate_sha256", return_value="invalid"):
    with patch.object(m.ort, "InferenceSession") as create_session:
        try:
            m.load_model(m.ROOT / "models" / "1.0.0")
        except ValueError as error:
            if "SHA-256 mismatch" not in str(error):
                raise
            create_session.assert_not_called()
            print("PASS - rejected before loading")
        else:
            raise AssertionError("Accepted an invalid checksum")
'@ | python -
```

## 5. Implement golden_validation.py

Create `golden_validation.py` beside `local_inference.py`. This optional local test uses the same prediction function as the sample run. The interview also requires the supplied endpoint checker once the API is running.

```python
import argparse
import json

import numpy as np

from local_inference import ROOT, VERSIONS, load_model, predict


def read_golden_data(path):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    if len(records) != 127:
        raise ValueError(f"Expected 127 golden cases, found {len(records)}")
    return records


def validate_golden(session, card, records):
    instances = [record["instance"] for record in records]
    expected = [record["expected"] for record in records]
    expected_labels = np.array([item["label"] for item in expected])
    expected_scores = np.array([item["risk_score"] for item in expected])

    labels, scores = predict(session, card, instances)
    if labels.shape != expected_labels.shape or scores.shape != expected_scores.shape:
        raise ValueError("Expected one label and one risk score per case")

    label_ok = labels == expected_labels
    score_ok = np.isclose(scores, expected_scores, atol=0.0001, rtol=0)
    failed = np.flatnonzero(~(label_ok & score_ok))

    for i in failed:
        print(f"Case {i + 1}: expected {expected[i]}, "
              f"got label={labels[i]}, risk_score={scores[i]:.8f}")

    print(f"Total: {len(records)}  Passed: {len(records) - len(failed)}  "
          f"Failed: {len(failed)}")
    return len(failed) == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=VERSIONS, default="1.0.0")
    args = parser.parse_args()
    model_dir = ROOT / "models" / args.version
    print("Model version:", args.version)
    session, card = load_model(model_dir)
    records = read_golden_data(model_dir / "golden.jsonl")
    passed = validate_golden(session, card, records)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

## 6. Verify all versions

```powershell
foreach ($version in '1.0.0', '1.1.0', '1.2.0') {
    python golden_validation.py --version $version
    if ($LASTEXITCODE -ne 0) { throw "Validation failed for $version" }
}
```

Expected output for a successful baseline run

```text
Model version: 1.0.0
Total: 127  Passed: 127  Failed: 0
```

- [ ] Importing the module triggers no inference.
- [ ] The baseline sample matches the README.
- [ ] A bad checksum stops session creation.
- [ ] Each version passes 127 cases and exits with code `0`.

If cases fail, inspect the first reported case, the version directory, feature order and score column. Keep full precision until comparison. See [How golden validation works](z-understanding.md#how-golden-validation-works).

## 7. Serve predictions with FastAPI

**Goal:** Run version `1.0.0` on port `8080`, score the two sample accounts over HTTP and reject invalid requests before inference. You can complete this stage locally without Docker or AWS.

### How a request reaches the model

```text
PowerShell or Swagger UI
    -> Uvicorn on 127.0.0.1:8080
    -> FastAPI selects POST /v1/predict
    -> Pydantic validates the body  -> invalid input returns HTTP 422
    -> predict() orders features and builds a float32 matrix
    -> the existing ONNX session scores the batch
    -> FastAPI validates the response and returns JSON
```

| Method | Path | What to verify |
| --- | --- | --- |
| GET | `/healthz` | The verified model session is available |
| GET | `/v1/model` | Name, deployed version and verified SHA-256 |
| POST | `/v1/predict` | One prediction per account, in request order |
| GET | `/metrics` | Prometheus text output, added in the next phase |

FastAPI also generates `/docs` for interactive testing. The interview requires all four routes above. This stage implements the first three.

### Prepare the files

Run these commands from the project root with your virtual environment active.

```powershell
python -c "from local_inference import ROOT, load_model, predict; print(ROOT)"
python -c "import fastapi, pydantic, uvicorn; print(fastapi.__version__, pydantic.__version__, uvicorn.__version__)"
```

The first command should print your project directory without running sample inference. Your current [local_inference.py](local_inference.py) already exposes the required functions.

| File | Role in this phase |
| --- | --- |
| [service/app.py](service/app.py) | Replace the starter skeleton with blocks A through E below, in order |
| [service/requirements.txt](service/requirements.txt) | Supplies the application packages installed in Step 1 |
| [local_inference.py](local_inference.py) | Owns SHA-256 verification, model loading, feature ordering and prediction |
| [data/sample_request.json](data/sample_request.json) | Provides the same two accounts used during local inference |
| [tools/validate_endpoint.py](tools/validate_endpoint.py) | Tests the running HTTP service after instrumentation |

**Keep one FastAPI application and one handler per route.** Remove the starter's placeholder routes when you implement these blocks. The PowerShell commands belong in the terminal.

### A. Imports and model selection

```python
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from local_inference import ROOT, load_model, predict

MODEL_DIR = Path(os.environ.get("MODEL_DIR", ROOT / "models" / "1.0.0"))
```

`MODEL_DIR` selects a directory containing both `model.onnx` and `model_card.json`. The fallback points at the baseline. A relative environment value resolves from the directory where Uvicorn starts. The commands below use an absolute path to avoid ambiguity.

The application reads the variable when Python imports the module. Restart the server after changing the variable. Later you can use the same setting to select a read-only Docker volume.

### B. Define the request and response schemas

```python
class Instance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    account_age_days: int = Field(ge=0, le=20_000)
    txn_count_24h: int = Field(ge=0, le=10_000)
    inbound_amount_24h: float = Field(ge=0, le=1_000_000_000)
    outbound_amount_24h: float = Field(ge=0, le=1_000_000_000)
    pct_outbound_within_1h: float = Field(ge=0, le=1)
    unique_counterparties_7d: int = Field(ge=0, le=10_000)
    night_txn_ratio: float = Field(ge=0, le=1)
    kyc_tier: int = Field(ge=0, le=2)


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    instances: list[Instance] = Field(min_length=1, max_length=64)


class Prediction(BaseModel):
    label: int = Field(ge=0, le=1)
    risk_score: float = Field(ge=0, le=1, allow_inf_nan=False)


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    predictions: list[Prediction]
```

`Instance` describes one account. `PredictRequest` describes the outer JSON object. FastAPI validates both levels before invoking the prediction handler. Compare the eight fields with the [model card](models/1.0.0/model_card.json).

| Constraint | Example | Effect |
| --- | --- | --- |
| Required field | Missing `kyc_tier` | Reject the record because no default exists |
| `extra="forbid"` | Unexpected `customer_id` | Reject unknown keys at either level |
| `strict=True` | `"txn_count_24h": "10"` | Reject a numeric string |
| `allow_inf_nan=False` | A nonfinite risk feature | Reject NaN or infinity |
| `ge` and `le` | `kyc_tier` between 0 and 2 | Include both endpoints |
| `gt` and `lt` | A hypothetical `gt=0` | Exclude the boundary |
| `min_length` and `max_length` | 1 through 64 accounts | Reject empty and oversized batches |

The HTTP limit applies to each request. The direct ONNX test in Step 5 can still score 127 cases together. If one account is invalid, the entire request fails validation.

### C. Load and verify the model at startup

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    session, card = load_model(MODEL_DIR)
    app.state.session = session
    app.state.model_card = card
    print("Loaded", card["model_name"], card["model_version"])
    try:
        yield
    finally:
        del app.state.session
        del app.state.model_card


app = FastAPI(
    title="Transaction Risk Scorer",
    description="Score synthetic bank account transactions",
    version="1.0.0",
    lifespan=lifespan,
)
```

1. **Startup.** Before `yield`, `load_model()` verifies SHA-256 and creates the ONNX session. Allow an integrity exception to stop startup. The application must never serve an unverified artifact.
2. **Serving.** Each worker keeps one session in `app.state` and reuses it across requests. A reload creates a fresh worker and runs startup again.
3. **Shutdown.** After `yield`, the `finally` block removes the shared references when the application stops.

The `version` on `FastAPI(...)` describes the HTTP application in Swagger. The model version returned to clients comes from the loaded card. Changing the model can leave the API version unchanged.

### D. Handle invalid input and expose service status

```python
@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {"location": list(error["loc"]), "message": error["msg"]}
                for error in exc.errors()
            ]
        },
    )


@app.get("/healthz")
def healthz(request: Request):
    if getattr(request.app.state, "session", None) is None:
        return JSONResponse(status_code=503, content={"status": "unhealthy"})
    return {"status": "healthy"}


@app.get("/v1/model")
def model_info(request: Request):
    card = request.app.state.model_card
    return {
        "model_name": card["model_name"],
        "model_version": card["model_version"],
        "sha256": card["artifact"]["sha256"],
    }
```

FastAPI already handles ordinary validation errors. The custom handler returns only the failing location and message. This avoids echoing raw input that could contain nonfinite numbers and cause JSON serialization to fail.

A successful health check means the session is available. If startup fails, Uvicorn may refuse connections entirely. The `503` response covers a running application with a missing session. Deployment checks can query `/v1/model` to identify the live version before a switch and verify it after rollback.

### E. Implement batch prediction

```python
@app.post("/v1/predict", response_model=PredictResponse)
def predict_endpoint(body: PredictRequest, request: Request):
    state = request.app.state
    instances = [item.model_dump() for item in body.instances]
    labels, scores = predict(state.session, state.model_card, instances)

    predictions = [
        Prediction(label=int(label), risk_score=float(score))
        for label, score in zip(labels, scores, strict=True)
    ]
    return PredictResponse(
        model_name=state.model_card["model_name"],
        model_version=state.model_card["model_version"],
        predictions=predictions,
    )
```

- `model_dump()` converts each validated Pydantic object into the dictionary expected by `predict()`.
- The helper builds one matrix in model-card order. A two-account request yields a `(2, 8)` matrix.
- `zip(..., strict=True)` pairs labels and scores in order and raises an error if their lengths differ.
- `int()` and `float()` convert NumPy values into native Python numbers. Keep the score unrounded for golden comparisons.
- `response_model` documents the response in Swagger and checks its structure.

## 8. Run and test the local API

### Terminal 1 — Start Uvicorn

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
.\.venv\Scripts\Activate.ps1
$env:MODEL_DIR = (Resolve-Path .\models\1.0.0).Path
python -m uvicorn service.app:app --host 127.0.0.1 --port 8080 --reload
```

| Argument | Meaning |
| --- | --- |
| `python -m uvicorn` | Run Uvicorn with the active interpreter |
| `service.app:app` | Import the `app` object from `service/app.py` |
| `--host 127.0.0.1` | Listen on the local machine |
| `--port 8080` | Use the interview port |
| `--reload` | Restart on Python edits during development |

Wait for `Loaded txn-risk-scorer 1.0.0` and `Application startup complete`. Keep this terminal open. For repeatable performance tests, restart without `--reload`.

### Terminal 2 — Check health and model identity

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
$base = 'http://127.0.0.1:8080'
Invoke-RestMethod "$base/healthz"
$model = Invoke-RestMethod "$base/v1/model"
$model | ConvertTo-Json
$model.sha256 -eq (Get-FileHash .\models\1.0.0\model.onnx -Algorithm SHA256).Hash
```

Expect `healthy`, the following baseline identity and a final `True`.

```json
{
  "model_name": "txn-risk-scorer",
  "model_version": "1.0.0",
  "sha256": "0960c52f8105da3477b915008a1769f44c5f07079ae24e2c015a62fe8437b922"
}
```

### Score the supplied sample

```powershell
$body = Get-Content .\data\sample_request.json -Raw
$result = Invoke-RestMethod -Uri "$base/v1/predict" -Method Post -ContentType 'application/json' -Body $body
$result | ConvertTo-Json -Depth 10
```

Expected baseline output, rounded here for readability:

```json
{
  "model_name": "txn-risk-scorer",
  "model_version": "1.0.0",
  "predictions": [
    {"label": 0, "risk_score": 0.0254},
    {"label": 1, "risk_score": 0.9204}
  ]
}
```

Compare the labels and scores with Step 4. In [Swagger UI](http://127.0.0.1:8080/docs), expand **POST /v1/predict**, choose **Try it out**, paste the contents of [sample_request.json](data/sample_request.json) and choose **Execute**. The response should match PowerShell.

### Exercise validation boundaries

Use these checks in Terminal 2. They change copies in memory and leave the supplied request untouched.

```powershell
function Test-RiskRequestStatus([string]$Json, [int]$Expected) {
    try {
        $reply = Invoke-WebRequest -UseBasicParsing -Uri "$base/v1/predict" -Method Post -ContentType 'application/json' -Body $Json
        $actual = [int]$reply.StatusCode
    } catch {
        if ($null -eq $_.Exception.Response) { throw }
        $actual = [int]$_.Exception.Response.StatusCode
    }
    if ($actual -ne $Expected) { throw "Expected HTTP $Expected, got $actual" }
    "PASS HTTP $actual"
}

Test-RiskRequestStatus '{"instances":[]}' 422
Test-RiskRequestStatus '{"instances":{}}' 422
Test-RiskRequestStatus '{"instances":' 422

$one = ($body | ConvertFrom-Json).instances[0]
foreach ($count in 1, 10, 64, 65) {
    $batch = @{ instances = @($one) * $count } | ConvertTo-Json -Depth 10
    $expected = if ($count -le 64) { 200 } else { 422 }
    Test-RiskRequestStatus $batch $expected
}

$bad = $body | ConvertFrom-Json
$bad.instances[0].kyc_tier = 3
Test-RiskRequestStatus ($bad | ConvertTo-Json -Depth 10) 422

$bad = $body | ConvertFrom-Json
$bad.instances[0].account_age_days = '100'
Test-RiskRequestStatus ($bad | ConvertTo-Json -Depth 10) 422

$bad = $body | ConvertFrom-Json
$bad.instances[0].PSObject.Properties.Remove('night_txn_ratio')
Test-RiskRequestStatus ($bad | ConvertTo-Json -Depth 10) 422

$bad = $body | ConvertFrom-Json
$bad.instances[0] | Add-Member -NotePropertyName customer_id -NotePropertyValue 123
Test-RiskRequestStatus ($bad | ConvertTo-Json -Depth 10) 422
```

For these handlers, expect HTTP 200 for valid batches and 422 for invalid inputs. The interview accepts 4xx responses for bad requests. A 5xx indicates a server error worth investigating in Terminal 1.

### Switch versions and restore the baseline

In Terminal 1, press **Ctrl+C**. Change the environment variable in that same terminal and restart.

```powershell
$env:MODEL_DIR = (Resolve-Path .\models\1.1.0).Path
python -m uvicorn service.app:app --host 127.0.0.1 --port 8080 --reload
```

In Terminal 2, confirm the new identity and submit the original request again.

```powershell
Invoke-RestMethod "$base/v1/model"
Invoke-RestMethod -Uri "$base/v1/predict" -Method Post -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 10
```

Expect `1.1.0` in both responses. Scores may differ. This demonstrates model selection only. The release gate will decide promotion later.

Stop Uvicorn again in Terminal 1, then restore the interview baseline.

```powershell
$env:MODEL_DIR = (Resolve-Path .\models\1.0.0).Path
python -m uvicorn service.app:app --host 127.0.0.1 --port 8080
```

### Troubleshooting

| Symptom | First check |
| --- | --- |
| `No module named local_inference` | Start from `mlops_project` with `service.app:app` |
| Missing package | Confirm `python` points to `.venv` and revisit Step 1 |
| Model file missing | Check `$env:MODEL_DIR` in Terminal 1 and list its contents |
| Integrity check fails | Compare the file hash with the selected card and stop until the mismatch is resolved |
| Address already in use | Stop your previous Uvicorn process before restarting |
| Wrong version | Restart from the terminal where you set `MODEL_DIR` |
| Unexpected 422 | Inspect the error location and compare the submitted JSON with the sample |
| Wrong scores | Verify feature order, `float32`, score column and selected version |

### Completion checklist

- [ ] Startup verifies SHA-256 before serving requests.
- [ ] Health and model identity match the selected artifact.
- [ ] Swagger and PowerShell return the expected two baseline predictions.
- [ ] Valid batches of 1 and 64 succeed. Empty and 65-record batches fail.
- [ ] Missing, extra, incorrectly typed and out-of-range fields return 4xx.
- [ ] Switching versions requires no Python edits. Version `1.0.0` is running again.

## 9. Instrument FastAPI with Prometheus

These examples reflect [service/app.py](service/app.py). **The instrumentation is already in place.** Review it here and continue to [Step 10](#10-test-prometheus-instrumentation-locally) for testing. Registering counters twice can prevent startup.

> Python blocks belong inside `service/app.py`. PowerShell runs the test commands. Activating `.venv` selects an interpreter but leaves the terminal in PowerShell.

```text
HTTP request -> timer -> validation -> prediction endpoint
                            |                 |
                       invalid 422      count each label
                            |                 |
                            +-----------------+
                                     |
                         record status and duration

GET /metrics -> generate_latest() -> Prometheus text output
```

### A. Import the client and define the metrics

The service requirements include `prometheus-client`. Import `Response` alongside `JSONResponse`. Define the metrics once at module level, after `MODEL_DIR` and before the Pydantic classes.

```python
from fastapi.responses import JSONResponse, Response
import time
from prometheus_client import (
    Counter,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)
```

```python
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
```

| Metric | Type | What it measures |
| --- | --- | --- |
| `http_requests_total` | Counter | Requests by method, endpoint and status |
| `http_request_duration_seconds` | Histogram | Elapsed seconds by method and endpoint |
| `model_predictions_total` | Counter | Accounts scored by label, 0 low risk and 1 high risk |

The two `.labels(...)` calls initialize zero-valued series when Uvicorn imports the module. Only `.inc()` adds to the count. You do not run `MODEL_PREDICTIONS.labels(...)` at the PowerShell prompt.

A histogram exposes `_count` for the number of observations, `_sum` for total elapsed seconds and cumulative `_bucket` series. The 0.3-second bucket includes observations up to 300 ms. The supplied checker measures end-to-end client latency separately.

### B. Measure requests in middleware

Place the middleware after `app = FastAPI(...)`.

```python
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
```

- Excluding `/metrics` prevents Prometheus scrapes from inflating application traffic.
- `time.perf_counter()` measures elapsed time while `call_next` runs validation and the handler.
- `finally` records observations even when an exception escapes. The default status remains 500 in that case.
- Route templates and `unmatched` keep label values predictable. Echo `X-Request-ID` in the response for correlation. Using unique IDs as metric labels would create a new time series per request.

### C. Increment once per prediction

The end of `predict_endpoint()` follows the list of validated predictions.

```python
    for prediction in predictions:
        MODEL_PREDICTIONS.labels(label=str(prediction.label)).inc()

    return PredictResponse(
        model_name=model_card["model_name"],
        model_version=model_card["model_version"],
        predictions=predictions
    )
```

Keep `.inc()` indented **inside the loop** and `return` **outside the loop**. One two-account request produces one duration observation and two prediction increments. Validation errors produce no predictions.

### D. Expose metrics

```python
@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST
        }
    )
```

`generate_latest()` serializes the registry in Prometheus text format. `include_in_schema=False` hides this endpoint from Swagger UI. You can still visit it directly.

## 10. Test Prometheus instrumentation locally

You only need FastAPI for these tests. The Prometheus server can be configured later.

### Terminal 1 — Start the baseline

Stop the previous Uvicorn process with **Ctrl+C** if it is still using port 8080.

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
.\.venv\Scripts\Activate.ps1
$env:MODEL_DIR = (Resolve-Path .\models\1.0.0).Path
python -m uvicorn service.app:app --host 127.0.0.1 --port 8080 --reload
```

Wait for startup to complete. Use one worker and avoid editing Python files during the test. A reload resets the in-memory counters.

### Terminal 2 — Record the starting values

Keep this terminal open for the remaining commands. Visit [the metrics endpoint](http://127.0.0.1:8080/metrics) or use the helper below to fetch a fresh snapshot each time.

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
$base = 'http://127.0.0.1:8080'
Invoke-RestMethod "$base/v1/model"

function Show-RiskMetrics {
    $metrics = (Invoke-WebRequest -UseBasicParsing -Uri "$base/metrics").Content
    $metrics -split "\n" | Select-String '^model_predictions_total|^http_(requests_total|request_duration_seconds_count).*endpoint="/v1/predict"'
}

Show-RiskMetrics
```

Confirm version `1.0.0`. Before the first prediction, expect the initialized series below.

```text
model_predictions_total{label="0"} 0.0
model_predictions_total{label="1"} 0.0
```

The prediction route's HTTP series appear after its first request. If you already sent traffic, compare **changes** from your starting values.

### Send ten valid requests

```powershell
$body = Get-Content .\data\sample_request.json -Raw
1..10 | ForEach-Object {
    $result = Invoke-RestMethod -Uri "$base/v1/predict" -Method Post -ContentType 'application/json' -Body $body
    if ($result.predictions.Count -ne 2) { throw "Expected two predictions" }
}
Show-RiskMetrics
```

The sample contains one low-risk account and one high-risk account for the baseline model.

| Series | Expected increase |
| --- | ---: |
| `http_requests_total` for POST `/v1/predict` with status 200 | 10 |
| `http_request_duration_seconds_count` for POST `/v1/predict` | 10 |
| `model_predictions_total` with label 0 | 10 |
| `model_predictions_total` with label 1 | 10 |

### Check rejected traffic

```powershell
try {
    Invoke-RestMethod -Uri "$base/v1/predict" -Method Post -ContentType 'application/json' -Body '{"instances":[]}'
    throw "Expected rejection of an empty batch"
} catch {
    if ([int]$_.Exception.Response.StatusCode -ne 422) { throw }
    "Received the expected HTTP 422"
}
Show-RiskMetrics
```

The 422 counter and duration count should each increase by one. Both prediction counters should stay unchanged because validation rejected the request before inference.

### Verify the optional request ID

```powershell
$headers = @{ 'X-Request-ID' = 'request-123' }
$response = Invoke-WebRequest -UseBasicParsing -Uri "$base/v1/predict" -Method Post -ContentType 'application/json' -Headers $headers -Body $body
$response.Headers['X-Request-ID']
Show-RiskMetrics
```

Expect `request-123`. This sends one more valid request. Starting from zero with no other prediction traffic, the full sequence should produce **11 successful prediction requests, 1 rejected request, 12 latency observations and 22 predictions** split equally between the two labels.

### Completion checklist

- [ ] `/metrics` returns text with both initialized label series.
- [ ] Ten valid sample requests produce twenty predictions.
- [ ] The rejected batch changes only the HTTP measurements.
- [ ] The response echoes the request ID.
- [ ] Repeated metrics scrapes leave the prediction counts unchanged.

## 11. Validate the running API

Run the supplied [endpoint validator](tools/validate_endpoint.py) unchanged. It sends HTTP requests to the same service a client would use. Keep the baseline running in Terminal 1 while you perform the checks in Terminal 2.

| Check | Local golden validation | Interview endpoint validator |
| --- | --- | --- |
| Prediction path | Calls ONNX through `predict()` | Sends requests to `/v1/predict` |
| Reference cases | Uses the version you select | Reads the live version from `/v1/model` and selects its golden file |
| Additional coverage | Isolates inference errors | Checks health, identity, HTTP responses, input validation, metrics and latency |

### Terminal 1 — Start the baseline without reload

Press **Ctrl+C** to stop the Step 10 server. Start a single worker without `--reload` so edits cannot restart the process during the load test.

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
.\.venv\Scripts\Activate.ps1
$env:MODEL_DIR = (Resolve-Path .\models\1.0.0).Path
python -m uvicorn service.app:app --host 127.0.0.1 --port 8080
```

Wait for `Application startup complete`.

### Terminal 2 — Check the target and available options

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
.\.venv\Scripts\Activate.ps1
$base = 'http://127.0.0.1:8080'
Invoke-RestMethod "$base/v1/model"
python .\tools\validate_endpoint.py --help
```

Confirm the live version is `1.0.0`. The validator can pass against another supplied version if its predictions match that version's golden file.

### A. Run functional checks first

```powershell
python .\tools\validate_endpoint.py --base-url $base --requests 0
$LASTEXITCODE
```

`--requests 0` skips only the load test. The functional checks still send traffic and change the metrics from Step 10.

| Check | Expected behaviour |
| --- | --- |
| Health | `/healthz` returns HTTP 200 |
| Model identity | `/v1/model` reports the name, version and matching SHA-256 |
| Prediction schema | The response contains the required fields and types |
| Golden cases | All 127 labels match and absolute risk score error is at most 0.0001 |
| Invalid requests | Bad inputs return 4xx responses |
| Metrics | `/metrics` serves Prometheus text format. Keep Step 10 for checking the actual counter values |
| Optional request ID | The response echoes `X-Request-ID` |
| Bonus numerical validation | NaN and infinity produce 4xx responses |

If health fails, inspect the Uvicorn logs first. The validator skips later checks when it cannot reach a healthy service. Fix the earliest failure and repeat this run.

### B. Run the complete interview check

```powershell
python .\tools\validate_endpoint.py --base-url $base
$LASTEXITCODE
```

The default load test sends **100 requests with 8 concurrent clients**. Aim for **zero request errors and client-side P95 below 300 ms**. For 100 successful requests sorted from fastest to slowest, P95 is the 95th time. A P95 of 65 ms means at least 95 requests finished within 65 ms.

The report also includes P50, P99, mean latency and requests per second. Client timings include the HTTP round trip, so they can differ from the middleware histogram.

### C. Save and inspect a JSON report

This command performs another full run. You can use it instead of B if you want a report on the first full run.

```powershell
python .\tools\validate_endpoint.py --base-url $base --json-report .\validation_report.json
$validationExit = $LASTEXITCODE
$validationExit
```

Capture the exit code immediately. Confirm the run wrote a fresh report before reading it, especially if the command exited unexpectedly.

```powershell
$report = Get-Content .\validation_report.json -Raw | ConvertFrom-Json
$report | Select-Object base_url, model_version, passed, failed, warnings
$report.load | Format-List
$report.checks | Where-Object { $_.status -ne 'PASS' } | Format-List
```

| Result | Interpretation | Action |
| --- | --- | --- |
| Exit `0` | No failed checks. Warnings can still appear | Review warnings and confirm the load test ran |
| Exit `1` with reported failures | At least one required check failed | Inspect `checks` and the service logs, then rerun |
| Execution error or missing report | Validation is incomplete | Verify the command, environment and service before proceeding |

A later deployment script can use the exit code to retain a validated deployment or restore the previous version on failure. The validator itself does not switch models.

### Completion checklist

- [ ] The model endpoint identifies `txn-risk-scorer` and the report confirms version `1.0.0`.
- [ ] All required checks pass and any warnings have been reviewed.
- [ ] The full report shows 100 requests, concurrency 8, zero errors and P95 below 300 ms.
- [ ] The full validator exits with code `0`.

## 12. Package the service with Docker

The [Dockerfile](Dockerfile) and [.dockerignore](.dockerignore) already exist. Review them here. If your baseline container is still running, skip to [Step 14](#14-build-the-release-gate) after confirming its identity.

| Saved baseline run | Checks passed | Failures / warnings | Requests / concurrency | Errors | P95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Local Python](validation_report.json) | 10 | 0 / 0 | 100 / 8 | 0 | 16.8 ms |
| [Docker](docker_validation_report.json) | 10 | 0 / 0 | 100 / 8 | 0 | 20.2 ms |

Both reports record model `1.0.0`. These are earlier measurements. Confirm the current deployment with `/v1/model`.

### A. Check the Docker engine

Run PowerShell in the project root with the virtual environment activated. Use Linux containers.

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
.\.venv\Scripts\Activate.ps1
docker version
docker info
docker ps -a
```

If the client cannot reach the server, start Docker Desktop and wait for the engine. If Docker is new to this machine, `docker run --rm hello-world` verifies a basic pull and run.

### B. Review the build context

The final dot in `docker build` selects the project root. This includes both `local_inference.py` and `service/app.py`. Docker applies these exclusions before sending files to the builder.

```dockerignore
# Python virtual environments
.venv/
venv/
env/

# Python cache
__pycache__/
*.pyc
*.pyo

# Git
.git/
.gitignore

# IDE
.vscode/
.idea/

# Environment variables
.env
.env.*

# Model artifacts
models/
*.onnx
*.pkl

# Datasets
data/
*.csv
*.jsonl

# Local testing and validation
tools/
golden_validation.py
local_inference_*.py
validation_report.json

# Deployment and monitoring
observability/
gate.py
deploy.py
release_policy.json

# Documentation
*.md

# Other files
CHECKSUMS.sha256
*.log
```

`.gitignore` controls Git tracking. `.dockerignore` controls the build context. Consider adding `*_validation_report.json` to exclude Docker reports too. The explicit `COPY` commands below already keep reports out of the image.

### C. Understand the image

```dockerfile
FROM python:3.12-slim

LABEL description="Transaction Risk Scoring API"

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_DIR=/models/current

COPY service/requirements.txt ./requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY local_inference.py ./

COPY service/app.py ./service/app.py

RUN useradd --create-home --uid 10001 appuser

USER appuser

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=3)"]

CMD ["python", "-m", "uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8080"]
```

| Instruction | Reason |
| --- | --- |
| `FROM` and `WORKDIR` | Provide Python 3.12 and make imports resolve from `/app` |
| `ENV` | Disable bytecode writes, flush logs promptly and select the mounted model directory |
| `COPY` and `RUN pip install` | Cache dependencies separately from frequently changed application code |
| `USER` | Run inference as UID 10001. The mounted files must be readable by this user |
| `EXPOSE` | Document port 8080. Publish it when starting the container |
| `HEALTHCHECK` | Probe `/healthz` every 30 seconds with a startup grace period and three retries |
| `CMD` | Bind Uvicorn to all container interfaces so the published port works |

Docker health status reports probe failures. The restart policy handles process exits. A running process marked unhealthy needs separate recovery logic.

### D. Build the application image

```powershell
docker build -t txn-risk-api:1.0.0 .
docker image ls txn-risk-api
docker image history txn-risk-api:1.0.0
```

The image tag identifies the application. All three compatible ONNX versions can use this same image. The host runs the release gate and validator, so scikit-learn stays in the host environment.

## 13. Test the Docker container

### A. Start the baseline once

Stop any host Uvicorn process with **Ctrl+C**. If `docker ps -a` already shows `txn-risk-scorer`, inspect it before continuing. Run the following only for a fresh container.

```powershell
$modelVersion = '1.0.0'
$modelPath = (Resolve-Path ".\models\$modelVersion").Path
docker run -d `
    --name txn-risk-scorer `
    --restart unless-stopped `
    -p 127.0.0.1:8080:8080 `
    --mount "type=bind,source=$modelPath,target=/models/current,readonly" `
    -e MODEL_DIR=/models/current `
    txn-risk-api:1.0.0
```

The bind mount supplies the matching model and card. The host publishes port 8080 only on loopback for local practice. The model directory is read-only inside the container.

### B. Inspect the running service

```powershell
docker ps
docker logs txn-risk-scorer
docker exec txn-risk-scorer ls -l /models/current
docker exec txn-risk-scorer whoami
docker exec txn-risk-scorer printenv MODEL_DIR
docker inspect --format '{{.State.Health.Status}}' txn-risk-scorer
docker inspect --format '{{.HostConfig.RestartPolicy.Name}}' txn-risk-scorer
```

Expect `appuser`, `/models/current`, `healthy` after the first successful probe, and `unless-stopped`. If the container repeatedly exits, inspect the logs for missing files, permission errors or a failed checksum.

### C. Exercise the four endpoints and repeat the validator

```powershell
$base = 'http://127.0.0.1:8080'
Invoke-RestMethod "$base/healthz"
Invoke-RestMethod "$base/v1/model"
$body = Get-Content .\data\sample_request.json -Raw
Invoke-RestMethod "$base/v1/predict" -Method Post -ContentType 'application/json' -Body $body | ConvertTo-Json -Depth 10
(Invoke-WebRequest -UseBasicParsing "$base/metrics").Content -split "\n" | Select-String '^http_requests_total|^model_predictions_total'
python .\tools\validate_endpoint.py --base-url $base --json-report docker_validation_report.json
$LASTEXITCODE
Get-Content .\docker_validation_report.json -Raw | ConvertFrom-Json | Format-List
```

Proceed when the validator exits with `0` and the live model is `1.0.0`. Keep the container running.

## 14. Build the release gate

**Interview Part 2.** Create `gate.py` in the project root. The examples from here onward are for you to implement. Keep the supplied policy, models, data and validator unchanged.

The golden test measures inference correctness. This gate measures ranking quality on the same 2,000 labeled accounts for every version. Use the continuous high-risk score. Binary labels lose the ordering needed for ROC AUC.

| Rule from [release_policy.json](release_policy.json) | Decision |
| --- | --- |
| Candidate AUC below 0.85 | Block |
| Current AUC minus candidate AUC greater than 0.02 | Block even if the minimum was met |
| Both limits met, including equality | Promote |
| Confirmed first deployment with no live model | Apply only the minimum |
| Unknown live version, invalid artifact or unreadable evaluation data | Stop and investigate |

### A. Implement gate.py

```python
import argparse
import csv
import json
import math
from urllib.request import urlopen

from sklearn.metrics import roc_auc_score

from local_inference import ROOT, load_model, predict

BASE = "http://127.0.0.1:8080"
VERSIONS = ("1.0.0", "1.1.0", "1.2.0")


def live_model():
    with urlopen(BASE + "/v1/model", timeout=5) as response:
        return json.load(response)


def evaluate(version, rows, labels, live=None):
    if version not in VERSIONS:
        raise ValueError("Unrecognized model version")
    session, card = load_model(ROOT / "models" / version)
    if card["model_version"] != version or card["model_name"] != "txn-risk-scorer":
        raise ValueError("Model identity mismatch")
    if live and (live["sha256"] != card["artifact"]["sha256"]
                 or live["model_name"] != card["model_name"]):
        raise ValueError("Live artifact differs from the local reference")
    _, scores = predict(session, card, rows)
    auc = float(roc_auc_score(labels, scores))
    if not math.isfinite(auc):
        raise ValueError("Invalid AUC")
    return auc


def decide(version, live):
    policy = json.loads((ROOT / "release_policy.json").read_text())
    with (ROOT / policy["eval_dataset"]).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    labels = [int(row.pop(policy["label_column"])) for row in rows]
    candidate = evaluate(version, rows, labels)
    minimum = policy["min_roc_auc"]
    allowed = candidate >= minimum
    reason = f"AUC={candidate:.6f} minimum={minimum}"
    if live is not None:
        current = live["model_version"]
        baseline = evaluate(current, rows, labels, live)
        limit = policy["max_roc_auc_drop_vs_current"]
        drop = baseline - candidate
        allowed = allowed and candidate >= baseline - limit
        reason += f" live={current} AUC={baseline:.6f} drop={drop:.6f} max={limit}"
    else:
        reason += " first deployment"
    print("PROMOTE" if allowed else "BLOCK", version, reason, flush=True)
    return allowed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=VERSIONS)
    parser.add_argument("--initial", action="store_true",
                        help="Use only when no model is deployed")
    args = parser.parse_args()
    try:
        live = None if args.initial else live_model()
        allowed = decide(args.version, live)
    except Exception as error:
        print("BLOCK", args.version, str(error).replace("\n", " "))
        allowed = False
    raise SystemExit(0 if allowed else 1)
```

`csv.DictReader` yields strings. Your existing `predict()` builds a numeric `float32` matrix in card order and returns the positive-class scores. Compare the full AUC values before formatting them for display. A negative drop means an improvement.

### B. Compare both candidates against the same live baseline

```powershell
Invoke-RestMethod http://127.0.0.1:8080/v1/model
.\.venv\Scripts\python.exe .\gate.py 1.1.0
$LASTEXITCODE
.\.venv\Scripts\python.exe .\gate.py 1.2.0
$LASTEXITCODE
```

Copy both output lines into your notes **before** deploying. Exit `0` allows deployment and `1` blocks it. Use `--initial` only for a confirmed empty environment. A connection failure alone cannot establish that nothing is deployed.

Choose the highest-AUC eligible version, including the baseline. If the baseline remains best, keep it live.

### C. Record the verdicts before deployment

| Candidate | Live version | Candidate AUC | Live AUC | Drop | Verdict and reason |
| --- | --- | --- | --- | --- | --- |
| 1.1.0 | 1.0.0 | 0.909843 | 0.911713 | 0.001871 | PROMOTE. Both policy limits met |
| 1.2.0 | 1.0.0 | 0.700235 | 0.911713 | 0.211478 | BLOCK. Failed both limits |

- [ ] Both candidates were scored against the same live model and evaluation rows.
- [ ] Each verdict includes the measured AUC and applicable thresholds.
- [ ] Exit codes match the verdicts. Investigate any operational error before treating it as a quality failure.
- [ ] Query `/v1/model` again and confirm that version `1.0.0` is still live. The gate makes no deployment changes.

## 15. Automate deployment and rollback

**Interview Part 3.** Review [deploy.py](deploy.py) alongside [gate.py](gate.py). This exercise assumes one deployment at a time, a running baseline named `txn-risk-scorer`, the Step 13 port binding and an unchanged application image. Run it on the Docker host. No Docker SDK is needed.

### A. Confirm the baseline

```powershell
$py = '.\.venv\Scripts\python.exe'
docker ps --filter name=txn-risk-scorer
docker port txn-risk-scorer 8080/tcp
Invoke-RestMethod http://127.0.0.1:8080/v1/model
```

Confirm port 8080 belongs to this container. Save your actual gate verdicts from Step 14. Do not assume the highest version number has the best AUC.

### B. Understand the switch

1. Capture the live identity and run `gate.py` with the same Python interpreter. A blocked gate leaves Docker untouched.
2. Prepare a **stopped** candidate with the running container's image ID and a new read-only model mount. Creating it first catches configuration problems before downtime.
3. Stop the old container, start the candidate and poll for readiness. Both use host port 8080, so a short interruption is expected.
4. Check the requested version and digest explicitly. The supplied checker selects golden cases using the version the API reports, so a healthy but wrong version could otherwise pass.
5. Run the unmodified endpoint checker. On success give the candidate the stable container name. On failure remove only the candidate, restart the original container and validate it again.

### C. Review the complete deployment script

The script below matches the implementation used for the rollback exercise. Keep the command-line entry point at the end. Without it Python only defines the functions and may exit successfully without deploying anything.

```python
import argparse
import json
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
from uuid import uuid4

from gate import BASE, VERSIONS, live_model
from local_inference import ROOT

NAME = "txn-risk-scorer"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def wait_ready(expected):
    deadline = time.monotonic() + 45
    last = "no response"
    while time.monotonic() < deadline:
        try:
            with urlopen(BASE + "/healthz", timeout=2) as response:
                if response.status != 200:
                    raise RuntimeError("Health check failed")
            actual = live_model()
            if all(actual.get(k) == expected[k]
                   for k in ("model_name", "model_version", "sha256")):
                return
            last = str(actual)
        except (URLError, OSError, ValueError) as error:
            last = str(error)
        time.sleep(1)
    raise RuntimeError(f"Readiness timeout. Last result: {last}")


def validate():
    subprocess.run(
        [sys.executable, str(ROOT / "tools/validate_endpoint.py"),
         "--base-url", BASE],
        check=True, timeout=180,
    )


def deploy(version, simulate_failure=False):
    previous = live_model()
    gate = subprocess.run([sys.executable, str(ROOT / "gate.py"), version])
    if gate.returncode:
        print("No switch. Live:", live_model()["model_version"])
        return 1

    old = json.loads(docker("container", "inspect", NAME))[0]
    old_id = old["Id"]
    bindings = old["NetworkSettings"]["Ports"].get("8080/tcp") or []
    if not old["State"]["Running"] or not any(
        p["HostPort"] == "8080" and p["HostIp"] == "127.0.0.1" for p in bindings
    ):
        raise RuntimeError("Expected txn-risk-scorer on 127.0.0.1:8080")

    folder = ROOT / "models" / version
    card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
    expected = {
        "model_name": card["model_name"],
        "model_version": version,
        "sha256": card["artifact"]["sha256"],
    }
    if live_model() != previous:
        raise RuntimeError("Live identity changed during evaluation. Retry.")

    # Prepare the new container before interrupting the existing service.
    token = uuid4().hex[:10]
    backup = f"{NAME}-previous-{token}"
    candidate = docker(
        "create", "--name", f"{NAME}-candidate-{token}",
        "--restart", "unless-stopped", "-p", "127.0.0.1:8080:8080",
        "--mount", f"type=bind,source={folder},target=/models/current,readonly",
        "-e", "MODEL_DIR=/models/current", old["Image"],
    )
    try:
        print(f"Switching {previous['model_version']} -> {version}", flush=True)
        docker("stop", old_id)
        docker("start", candidate)
        wait_ready(expected)
        validate()
        if simulate_failure:
            raise RuntimeError("Simulated failure after validation")
        docker("rename", old_id, backup)
        docker("rename", candidate, NAME)
    except (Exception, KeyboardInterrupt) as error:
        print("Switch failed. Restoring original container:", error, flush=True)
        try:
            docker("rm", "-f", candidate)
            original = json.loads(docker("container", "inspect", old_id))[0]
            if original["Name"] != "/" + NAME:
                docker("rename", old_id, NAME)
            if not original["State"]["Running"]:
                docker("start", old_id)
            wait_ready(previous)
            validate()
        except (Exception, KeyboardInterrupt) as recovery_error:
            print("ROLLBACK UNVERIFIED:", recovery_error, file=sys.stderr)
            print("Original ID:", old_id, "Candidate ID:", candidate, file=sys.stderr)
            return 2
        print("ROLLBACK verified. Live:", previous["model_version"])
        return 1

    print("DEPLOYED:", version, "Stopped backup:", backup)
    return 0


def main():
    parser = argparse.ArgumentParser(description="Gate and deploy a local model version.")
    parser.add_argument("version", choices=VERSIONS)
    parser.add_argument("--simulate-failure", action="store_true",
                        help="Exercise rollback after candidate validation")
    args = parser.parse_args()
    try:
        return deploy(args.version, args.simulate_failure)
    except Exception as error:
        print("Deployment aborted:", error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
```

## 16. Demonstrate safe deployment

### A. Verified rollback from 1.1.0 to 1.0.0

**Completed.** The following command deliberately triggered recovery after the candidate passed validation. Rerunning it temporarily switches the live model.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py .\deploy.py 1.1.0 --simulate-failure
$LASTEXITCODE
docker ps
Invoke-RestMethod http://127.0.0.1:8080/v1/model
```

The gate allowed `1.1.0` because its ROC AUC exceeded 0.85 and the reported drop of 0.001871 was below 0.02. The gate calculates the drop before rounding the displayed scores. The candidate had a slightly lower AUC than the baseline.

| Measured result | Candidate 1.1.0 | Restored 1.0.0 |
| --- | ---: | ---: |
| Checks passed | 10/10 | 10/10 |
| Failures / warnings | 0 / 0 | 0 / 0 |
| Golden cases matched | 127/127 | 127/127 |
| Requests / concurrency | 100 / 8 | 100 / 8 |
| Requests per second | 468.3 | 487.8 |
| P50 latency | 16.3 ms | 15.2 ms |
| P95 latency | 21.6 ms | 24.1 ms |
| P99 latency | 33.2 ms | 26.5 ms |
| Request errors | 0 | 0 |

The script printed `ROLLBACK verified. Live: 1.0.0`. Docker showed the original container `6b76112a9e59` healthy again, and `/v1/model` confirmed version `1.0.0`. Exit code `1` correctly signaled a failed release even though recovery succeeded.

### B. Evaluate 1.2.0

Run this from the project root. The explicit interpreter avoids the earlier PowerShell issue where `python` selected the global Python installation.

```powershell
$py = '.\.venv\Scripts\python.exe'
Invoke-RestMethod http://127.0.0.1:8080/v1/model
& $py .\gate.py 1.2.0
$gateExit = $LASTEXITCODE
"Gate exit code: $gateExit"
```

Confirm that the baseline is still `1.0.0` and record the printed AUC, drop and verdict in Step 14. Resolve any execution error before interpreting a block as a quality decision.

### C. Test the block path only after a quality BLOCK

Run this block only if the gate rejected `1.2.0` on quality. The deployment script runs the gate again. A fresh `PROMOTE` would authorize a real switch.

```powershell
$before = docker inspect --format '{{.Id}}' txn-risk-scorer
& $py .\deploy.py 1.2.0
$deployExit = $LASTEXITCODE
$after = docker inspect --format '{{.Id}}' txn-risk-scorer
"Exit=$deployExit Same container=$($before -eq $after)"
Invoke-RestMethod http://127.0.0.1:8080/v1/model
```

Expect `BLOCK`, `No switch`, exit 1, the same container ID and version `1.0.0`. A blocked release stops before Docker changes anything. Rollback is needed only after a switch begins.

### D. Select the best eligible model

- If `1.2.0` is blocked or its AUC does not exceed the baseline, keep `1.0.0` live. It already outscored `1.1.0`.
- If `1.2.0` passes and has the highest AUC, run the following real deployment without the simulation flag.

```powershell
& $py .\deploy.py 1.2.0
$deployExit = $LASTEXITCODE
"Deployment exit=$deployExit"
docker ps -a --filter name=txn-risk-scorer
Invoke-RestMethod http://127.0.0.1:8080/v1/model
```

| Result | Interpretation |
| --- | --- |
| `0` and `DEPLOYED` | Candidate passed validation. The old container remains stopped under a unique backup name. |
| `1` | Check the output for a gate block, preflight error or verified rollback. |
| `2` and `ROLLBACK UNVERIFIED` | Inspect both container IDs, logs and port ownership before retrying. Invalid command arguments can also return 2. |

### Interview evidence

- [x] Demonstrated candidate startup, validation and automatic rollback.
- [x] Verified the original container ID, model identity and service health.
- [x] Recorded the `1.2.0` gate rejection and reported deployment exit code 1.
- [ ] Confirm the same container ID before and after the blocked attempt.
- [x] Selected `1.0.0` with the highest eligible AUC of 0.911713. Version `1.1.0` passed with a lower score and `1.2.0` failed both limits.

## 17. Configure the Prometheus server

**Interview Part 4 · Local Docker setup.** FastAPI already exposes `/metrics`. Prometheus collects snapshots every 15 seconds, stores them in a time-series database and lets you query changes over time. The interview EC2 instance already runs Prometheus. Use these container setup instructions for local practice only.

```text
Browser -> 127.0.0.1:9090 -> prometheus -> /prometheus (named volume)
                                  |
                         mlops-network (Docker DNS)
                                  |
                                  +--> http://txn-risk-scorer:8080/metrics
```

### A. Check the baseline and connect the containers

Run the PowerShell blocks in the same terminal. Start with the healthy `txn-risk-scorer` container from Step 16.

```powershell
Set-Location C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
docker ps -a
Invoke-RestMethod http://127.0.0.1:8080/v1/model
docker network ls
```

If `mlops-network` already exists, reuse it. Connect the application only if it is missing from the network.

```powershell
if ('mlops-network' -notin (docker network ls --format '{{.Name}}')) {
    docker network create mlops-network
}
$members = docker network inspect mlops-network --format '{{range .Containers}}{{println .Name}}{{end}}'
if ('txn-risk-scorer' -notin $members) {
    docker network connect mlops-network txn-risk-scorer
}
docker network inspect mlops-network
```

Check that `Containers` includes `txn-risk-scorer`. Docker DNS resolves that name on the shared network. Inside the Prometheus container, `localhost` points to Prometheus itself. Keep using `127.0.0.1:8080` from Windows.

### B. Review the existing configuration

[observability/prometheus.yml](observability/prometheus.yml) already contains the two scrape jobs. Do not append duplicate jobs.

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

rule_files:
  - /etc/prometheus/rules/alerts.yml

scrape_configs:

  - job_name: "prometheus"
    static_configs:
      - targets:
          - "localhost:9090"

  - job_name: "txn-risk-scorer"
    metrics_path: /metrics
    static_configs:
      - targets:
          - "txn-risk-scorer:8080"
```

| Setting | Meaning |
| --- | --- |
| `scrape_interval` | Collect samples every 15 seconds |
| `evaluation_interval` | Evaluate alert rules every 15 seconds |
| `rule_files` | Read the rule file at its path inside the container |
| `prometheus` | Monitor the server itself |
| `txn-risk-scorer` | Collect the application's `/metrics` output using the interview job name |

[observability/alerts.yml](observability/alerts.yml) currently has an empty `rules: []` list. That is expected until Step 18. The comment about `localhost:8080` in that file describes the interview host. The local Docker target is `txn-risk-scorer:8080`.

### C. Prepare storage and validate the configuration

```powershell
$promConfig = (Resolve-Path .\observability\prometheus.yml).Path
$alertConfig = (Resolve-Path .\observability\alerts.yml).Path
$image = 'prom/prometheus:latest'
docker volume create prometheus-data
docker pull $image
docker image ls prom/prometheus
```

The named volume preserves historical samples when the container is recreated. For repeatable builds, record the tested image digest and pin it in future runs.

```powershell
$mounts = @(
    '--mount', "type=bind,source=$promConfig,target=/etc/prometheus/prometheus.yml,readonly",
    '--mount', "type=bind,source=$alertConfig,target=/etc/prometheus/rules/alerts.yml,readonly"
)
docker run --rm --entrypoint /bin/promtool @mounts $image check config /etc/prometheus/prometheus.yml
if ($LASTEXITCODE -ne 0) { throw 'Fix the configuration before starting Prometheus.' }
```

`@mounts` passes both read-only file mounts to Docker. Using the same mounts for validation and startup lets `promtool` check the rule file at the exact path Prometheus will read.

### D. Start Prometheus

For a fresh installation, run the following once. If `docker ps -a` already lists `prometheus`, inspect it first. Use `docker start prometheus` for a stopped container with the same configuration. Docker cannot create a second container with the same name.

```powershell
docker run -d `
    --name prometheus `
    --network mlops-network `
    --restart unless-stopped `
    -p 127.0.0.1:9090:9090 `
    @mounts `
    --mount 'type=volume,source=prometheus-data,target=/prometheus' `
    $image `
    --config.file=/etc/prometheus/prometheus.yml `
    --storage.tsdb.path=/prometheus `
    --web.enable-lifecycle
```

The lifecycle flag allows a configuration reload over HTTP. Keep the published port bound to loopback for this local exercise. The restart policy applies when the process exits unexpectedly.

### E. Verify readiness and both scrape targets

```powershell
docker ps
docker logs --tail 30 prometheus
$prom = 'http://127.0.0.1:9090'
Invoke-RestMethod "$prom/-/ready"
```

Wait for one or two scrape intervals, then open [Prometheus targets](http://127.0.0.1:9090/targets) or query the API.

```powershell
$targets = Invoke-RestMethod "$prom/api/v1/targets"
$targets.data.activeTargets | Select-Object scrapeUrl, health, lastError
```

| Expected scrape URL | Health |
| --- | --- |
| `http://localhost:9090/metrics` | up |
| `http://txn-risk-scorer:8080/metrics` | up |

Readiness confirms the server can answer queries. Target health confirms it can collect metrics. If a target is down, inspect `lastError` before continuing.

### F. Explore PromQL

Enter these expressions individually in the [Prometheus query interface](http://127.0.0.1:9090/). The `up` metric comes from Prometheus. A value of 1 means the latest scrape succeeded. A value of 0 means it failed.

| Question | PromQL |
| --- | --- |
| Which targets are reachable? | `up` |
| Can Prometheus scrape FastAPI? | `up{job="txn-risk-scorer"}` |
| How many requests reached each route and status? | `http_requests_total{job="txn-risk-scorer"}` |
| How many accounts were scored per label? | `sum by (label) (model_predictions_total{job="txn-risk-scorer"})` |
| How many low-risk predictions? | `model_predictions_total{job="txn-risk-scorer",label="0"}` |
| How many high-risk predictions? | `model_predictions_total{job="txn-risk-scorer",label="1"}` |

**Prediction requests per second over five minutes**

```promql
sum(rate(http_requests_total{job="txn-risk-scorer",endpoint="/v1/predict",method="POST"}[5m]))
```

**Estimated P95 request duration in milliseconds**

```promql
1000 * histogram_quantile(
  0.95,
  sum by (le) (
    rate(http_request_duration_seconds_bucket{job="txn-risk-scorer",endpoint="/v1/predict",method="POST"}[5m])
  )
)
```

Keep `le` when aggregating buckets. The histogram estimates server-side latency. The Step 11 checker measures client-side latency directly. Rate queries need multiple scrapes, and P95 can return `NaN` when there are no recent observations.

### G. Generate traffic and check the change

Record the two prediction counters first. Run this sample only against the baseline version `1.0.0` for the expected split below.

```powershell
$body = Get-Content .\data\sample_request.json -Raw
1..100 | ForEach-Object {
    Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/predict' `
        -Method Post -ContentType 'application/json' -Body $body -ErrorAction Stop | Out-Null
    Start-Sleep -Milliseconds 200
}
Start-Sleep -Seconds 16
```

Repeat the queries after the next successful scrape. With no other prediction traffic or restarts, expect increases of **100 requests, 100 low-risk predictions and 100 high-risk predictions**. Each request contains two accounts. Earlier validation runs contribute to the total counts. This repeated sample tests monitoring and cannot establish the normal production risk distribution.

### H. Preserve monitoring during future deployments

The current [deploy.py](deploy.py) creates candidates on the default Docker network. Connecting today's container manually only affects that container. Before your next local model switch, add the network argument inside the existing `docker("create", ...)` call after creating `mlops-network`.

```python
candidate = docker(
    "create", "--name", f"{NAME}-candidate-{token}",
    "--network", "mlops-network",
    "--restart", "unless-stopped", "-p", "127.0.0.1:8080:8080",
    "--mount", f"type=bind,source={folder},target=/models/current,readonly",
    "-e", "MODEL_DIR=/models/current", old["Image"],
)
```

After a successful rename to `txn-risk-scorer`, check the target again. A scrape can fail temporarily while the old container is stopped and the candidate still has its temporary name. Keep the network argument specific to environments where this network exists.

### Troubleshooting

| Symptom | Check |
| --- | --- |
| Docker reports a duplicate container name | Inspect `docker ps -a` and reuse the existing container if configured correctly |
| `no such host` for the application | Verify both names appear in `docker network inspect mlops-network` |
| Connection refused | Check container logs, the internal port 8080 and Uvicorn binding `0.0.0.0` |
| Target up but no prediction series | Verify `/metrics`, send a valid request and wait for another scrape |
| Missing configuration after reopening PowerShell | Recreate the variables in C and E. Running containers keep their original mounts |

### Completion checklist

- [ ] Prometheus is ready on port 9090 and both targets report `up`.
- [ ] The application query returns `1`.
- [ ] The sample traffic increases both label counters as expected.
- [ ] The rate and latency queries return observations after traffic.
- [ ] Future candidate containers join `mlops-network`.

**Next:** Step 18 covers the two interview alerts for service availability and abnormal prediction distribution.
