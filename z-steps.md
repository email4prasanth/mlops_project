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
python .\gate.py 1.1.0
$LASTEXITCODE
python .\gate.py 1.2.0
$LASTEXITCODE
```

Copy both output lines into your notes **before** deploying. Exit `0` allows deployment and `1` blocks it. Use `--initial` only for a confirmed empty environment. A connection failure alone cannot establish that nothing is deployed.

Choose the highest-AUC eligible version, including the baseline. If the baseline remains best, keep it live.

### C. Record the verdicts before deployment

| Candidate | Live version | Candidate AUC | Live AUC | Drop | Verdict and reason |
| --- | --- | --- | --- | --- | --- |
| 1.1.0 | 1.0.0 | | | | |
| 1.2.0 | 1.0.0 | | | | |

- [ ] Both candidates were scored against the same live model and evaluation rows.
- [ ] Each verdict includes the measured AUC and applicable thresholds.
- [ ] Exit codes match the verdicts. Investigate any operational error before treating it as a quality failure.
- [ ] Query `/v1/model` again and confirm that version `1.0.0` is still live. The gate makes no deployment changes.

## 15. Automate deployment and rollback

**Interview Part 3.** Create `deploy.py` alongside `gate.py`. This exercise assumes one deployment at a time, a running baseline named `txn-risk-scorer`, the Step 13 port binding and an unchanged application image. Run it on the Docker host. No Docker SDK is needed.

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

### C. Create deploy.py

Combine these three Python blocks in order. The first block wraps Docker commands and checks the actual HTTP service.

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
```

`sys.executable` keeps the gate and checker on the same interpreter as `deploy.py`. This avoids the earlier PowerShell issue where `python` selected the global Python 3.15 installation.

The second block performs the switch. Docker IDs remain stable across renames. The old container keeps its original environment, model mount and restart policy.

```python
def deploy(version, simulate_failure):
    previous = live_model()
    gate = subprocess.run([sys.executable, str(ROOT / "gate.py"), version])
    if gate.returncode:
        print("No switch. Live:", live_model()["model_version"])
        return 1

    old = json.loads(docker("inspect", NAME))[0]
    old_id = old["Id"]
    ports = old["NetworkSettings"]["Ports"].get("8080/tcp") or []
    if not old["State"]["Running"] or not any(p["HostPort"] == "8080" for p in ports):
        raise RuntimeError("Expected the running Step 13 container on port 8080")
    if live_model() != previous:
        raise RuntimeError("Live identity changed during the gate. Retry.")

    folder = ROOT / "models" / version
    card = json.loads((folder / "model_card.json").read_text())
    expected = {"model_name": card["model_name"], "model_version": version,
                "sha256": card["artifact"]["sha256"]}
    token = uuid4().hex[:10]
    backup = f"{NAME}-previous-{token}"
    candidate = docker(
        "create", "--name", f"{NAME}-candidate-{token}",
        "--restart", "unless-stopped", "-p", "127.0.0.1:8080:8080",
        "--mount", f"type=bind,source={folder},target=/models/current,readonly",
        "-e", "MODEL_DIR=/models/current", old["Image"],
    )

    renamed = False
    try:
        docker("stop", old_id)
        docker("start", candidate)
        wait_ready(expected)
        validate()
        if simulate_failure:
            raise RuntimeError("Practice failure after candidate validation")
        docker("rename", old_id, backup)
        renamed = True
        docker("rename", candidate, NAME)
    except (Exception, KeyboardInterrupt) as error:
        print("Switch failed:", error, flush=True)
        print("Restoring original container", old_id, flush=True)
        try:
            docker("rm", "-f", candidate)
            if renamed:
                docker("rename", old_id, NAME)
            docker("start", old_id)
            wait_ready(previous)
            validate()
        except (Exception, KeyboardInterrupt) as recovery_error:
            print("ROLLBACK UNVERIFIED:", recovery_error)
            print("Inspect original ID:", old_id, "candidate ID:", candidate)
            return 2
        print("ROLLBACK verified. Live:", previous["model_version"])
        return 1

    print("DEPLOYED:", version, "Stopped backup:", backup)
    return 0
```

The final block exposes the command-line interface. The practice flag deliberately takes the failure path after the real checker runs. It does not change the model, the policy or the checker.

```python
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("version", choices=VERSIONS)
    parser.add_argument("--simulate-failure", action="store_true")
    args = parser.parse_args()
    raise SystemExit(deploy(args.version, args.simulate_failure))
```

## 16. Demonstrate safe deployment

Use the same PowerShell terminal. Run the rollback drill **before** the real promotion so you can verify recovery to the baseline.

### A. Prove a blocked version leaves the container unchanged

Only run this case if a candidate actually received `BLOCK` for quality. Resolve operational errors first.

```powershell
$blocked = Read-Host 'Enter the version that received BLOCK'
$before = docker inspect --format '{{.Id}}' txn-risk-scorer
& $py .\deploy.py $blocked
$exit = $LASTEXITCODE
$after = docker inspect --format '{{.Id}}' txn-risk-scorer
"Exit=$exit Same container=$($before -eq $after)"
Invoke-RestMethod http://127.0.0.1:8080/v1/model
```

Expect the gate reason, exit 1, the original ID and the same live version.

### B. Exercise automatic rollback

Choose the best candidate that received `PROMOTE`. If no candidate qualifies, leave the baseline running and investigate the gate output. Never bypass the policy to force the drill.

```powershell
$approved = Read-Host 'Enter the best eligible candidate version'
$before = docker inspect --format '{{.Id}}' txn-risk-scorer
& $py .\deploy.py $approved --simulate-failure
$exit = $LASTEXITCODE
$after = docker inspect --format '{{.Id}}' txn-risk-scorer
"Exit=$exit Same container=$($before -eq $after)"
Invoke-RestMethod http://127.0.0.1:8080/v1/model
```

Confirm the candidate passed validation, the deliberate failure appeared, the original validator passed again and `ROLLBACK verified` was printed. Expect exit 1 because the release failed even though recovery succeeded. A gate rejection alone does not test rollback.

### C. Deploy the best eligible model

Proceed only if the selected candidate is the best eligible version, including the current baseline. Omit the simulation flag.

```powershell
& $py .\deploy.py $approved
$exit = $LASTEXITCODE
"Deployment exit=$exit"
docker ps -a --filter name=txn-risk-scorer
Invoke-RestMethod http://127.0.0.1:8080/v1/model
```

| Result | Meaning |
| --- | --- |
| `0` and `DEPLOYED` | Candidate passed the checker and owns the stable name |
| `1` | Read the output to distinguish a blocked gate, a preflight error and a verified rollback |
| `2` and `ROLLBACK UNVERIFIED` | Stop further deployments. Inspect both IDs, Docker logs and the port owner before attempting recovery |

On success the previous container stays stopped under a unique backup name. Each successful practice run leaves another stopped backup. The script assumes the local Step 13 configuration. It does not handle concurrent deployments or a host crash mid-switch.

Record the live version, both gate verdicts, original and restored IDs, validation summaries and final exit code for the interview.
