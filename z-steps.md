Learning roadmap
Phase	Topic	Status
1	Local environment setup	🟡 Start here
2	Understand ONNX model and model card	⏳
3	Test model predictions locally	⏳
4	Validate golden dataset	⏳
5	FastAPI and Pydantic	⏳
6	Dockerization	⏳
7	Automated release gate	⏳
8	Deployment and automatic rollback	⏳
9	Prometheus monitoring and alerting	⏳
10	Interview validation and documentation	⏳
11	Git, Terraform, EC2 and CI/CD	⏳ Additional practice
Phase 1 — Local environment setup
Step 1 — Navigate to your project
Open PowerShell in VS Code.
cd C:\Professional_Enhancment\DevOps_To_MLOps\mlops_project
Step 2 — Check Python and uv
python --version
uv --version
uv python list --only-installed
Your interview README specifies Python 3.12. Your current default Python appears to be 3.15, so let's create an isolated Python 3.12 environment using uv.
Step 3 — Create a virtual environment
uv venv --python 3.12 .venv
Activate it:
.\.venv\Scripts\Activate.ps1
Verify:
python --version
Expected:
Python 3.12.x
Step 4 — Install dependencies
The interviewer has already provided service/requirements.txt.
Get-Content .\service\requirements.txt
Install the dependencies:
uv pip install -r .\service\requirements.txt
Additionally, install Scikit-learn for the release gate.
uv pip install scikit-learn
Understand why we need these packages
Package	Purpose
fastapi	Build REST APIs
pydantic	Validate incoming request data
uvicorn	Run the FastAPI application
onnxruntime	Load and execute trained ONNX models
numpy	Convert input features into numerical arrays
prometheus-client	Expose monitoring metrics
scikit-learn	Calculate ROC AUC for model promotion
Step 5 — Verify dependencies
uv pip list
python -c "import fastapi, pydantic, uvicorn, onnxruntime, numpy, prometheus_client, sklearn; print('All dependencies imported successfully')"
Expected:
All dependencies imported successfully
Phase 2 — Understand your ML model
Before writing Python code, understand what the Data Science team has handed over to you.
models/
├── 1.0.0/
│   ├── model.onnx
│   ├── model_card.json
│   └── golden.jsonl
├── 1.1.0/
└── 1.2.0/
What is each file?
File	Purpose	DevOps analogy
model.onnx	Executable trained model	Compiled application artifact
model_card.json	Model metadata and specifications	Application manifest
golden.jsonl	Known inputs and expected predictions	Regression test cases
eval.csv	Dataset for measuring model quality	Acceptance testing dataset
release_policy.json	Model promotion conditions	Quality gate
CHECKSUMS.sha256	Artifact integrity verification	Artifact checksums
What is ONNX?
ONNX — Open Neural Network Exchange is a standardized format for representing machine learning models.

A Data Scientist can train a model using a supported framework and export it into ONNX format.
Scikit-learn / PyTorch / TensorFlow
                │
           ONNX Export
                │
           model.onnx
                │
           ONNX Runtime
                │
            Prediction
As an MLOps engineer, you can execute the exported model without needing the original training code.
Read these files
Get-Content .\models\1.0.0\model_card.json
Get-Content .\models\1.0.0\golden.jsonl -TotalCount 2
Get-Content .\data\sample_request.json
Get-Content .\release_policy.json
Focus on understanding:
- Model name and version.
- SHA-256 checksum.
- Input tensor name.
- Input data type.
- Feature order.
- Minimum and maximum feature values.
- Output labels.
- Output probabilities.
Do not modify any of these supplied files.
Your first assignment
Complete Phase 1 and inspect the files in Phase 2.

Share the output of:
python --version
uv pip list

Phase 2 — Local model inference
Objective: Load model version 1.0.0, pass sample input and generate predictions without FastAPI or Docker.
Step 1 — Create a Python file
Create local_inference.py in the project root.
mlops_project/
├── .venv/
├── data/
├── models/
├── observability/
├── service/
├── tools/
├── local_inference.py    # Create this
├── README.md
└── release_policy.json
We will build this script incrementally.
Step 2 — Import libraries
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
Library	Purpose
json	Read model metadata and sample requests
Path	Manage file and directory paths
numpy	Prepare numerical input for the model
onnxruntime	Execute the ONNX model
Step 3 — Define model paths
ROOT = Path(__file__).resolve().parent

MODEL_VERSION = "1.0.0"

MODEL_DIR = ROOT / "models" / MODEL_VERSION

MODEL_PATH = MODEL_DIR / "model.onnx"
MODEL_CARD_PATH = MODEL_DIR / "model_card.json"
SAMPLE_REQUEST_PATH = ROOT / "data" / "sample_request.json"
Using Path(__file__) allows your script to locate files independently of the working directory.
Step 4 — Read the model card
with open(MODEL_CARD_PATH) as file:
    model_card = json.load(file)

print("Model Name:", model_card["model_name"])
print("Model Version:", model_card["model_version"])
print("Input:", model_card["input"]["tensor_name"])
print("Data Type:", model_card["input"]["dtype"])
print("Shape:", model_card["input"]["shape"])
Run:
python local_inference.py
Understand the metadata before proceeding.
Step 5 — Load the ONNX model
Append the following:
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

print("Model loaded successfully")
What is InferenceSession?
Think of it as loading your trained model into memory and preparing it to accept prediction requests.
model.onnx
     │
     ▼
InferenceSession
     │
     ▼
Model ready in memory
     │
     ▼
Predict multiple requests
Later, in FastAPI, we will create this session once during application startup and reuse it for every request.
Step 6 — Inspect model inputs and outputs
for input_info in session.get_inputs():
    print("Input Name:", input_info.name)
    print("Input Shape:", input_info.shape)
    print("Input Type:", input_info.type)

for output_info in session.get_outputs():
    print("Output Name:", output_info.name)
    print("Output Shape:", output_info.shape)
    print("Output Type:", output_info.type)
Your model expects:
- One input tensor named features.
- Eight features per record.
- float32 numerical values.
- Two outputs, label and probabilities.
Step 7 — Read sample request
with open(SAMPLE_REQUEST_PATH) as file:
    request = json.load(file)

instances = request["instances"]

print("Number of records:", len(instances))
print(instances)
The supplied request contains two bank account records.
Step 8 — Extract feature order
This is a particularly important MLOps concept.
feature_order = sorted(
    model_card["input"]["feature_order"],
    key=lambda feature: feature["index"]
)

feature_names = [
    feature["name"]
    for feature in feature_order
]

print("Feature Names:", feature_names)
The model expects the following sequence.
Index	Feature
0	account_age_days
1	txn_count_24h
2	inbound_amount_24h
3	outbound_amount_24h
4	pct_outbound_within_1h
5	unique_counterparties_7d
6	night_txn_ratio
7	kyc_tier
Even if the incoming JSON fields arrive in a different order, the model must receive features in its trained order.

Incorrect ordering can produce incorrect predictions without raising an error.
Step 9 — Convert JSON into a NumPy array
features = np.array(
    [
        [instance[name] for name in feature_names]
        for instance in instances
    ],
    dtype=np.float32
)

print("Features:", features)
print("Shape:", features.shape)
print("Data Type:", features.dtype)
Expected shape:
Shape: (2, 8)
Data Type: float32
             8 Features
       ┌───────────────────────┐
Case 1 │ F1 F2 F3 F4 F5 F6 F7 F8 │
Case 2 │ F1 F2 F3 F4 F5 F6 F7 F8 │
       └───────────────────────┘
Two records, each containing eight features.
Step 10 — Generate predictions
input_name = model_card["input"]["tensor_name"]

labels, probabilities = session.run(
    None,
    {input_name: features}
)

print("Labels:", labels)
print("Probabilities:", probabilities)
Understanding session.run()
session.run(None, {"features": features})
- None requests all model outputs.
- "features" is the model's input tensor name.
- features contains the prepared NumPy array.
Step 11 — Extract risk scores
risk_scores = probabilities[:, 1]

print("Risk Scores:", risk_scores.round(4))
Expected results from your interview README:
Labels: [0 1]
Risk Scores: [0.0254 0.9204]
How to interpret the results
Account	Label	Risk score	Prediction
Account 1	0	0.0254	Low risk
Account 2	1	0.9204	High risk
Why probabilities[:, 1]?
The probabilities array contains two columns.
          Low Risk       High Risk
          Column 0       Column 1
          ────────       ─────────
Case 1    0.9746         0.0254
Case 2    0.0796         0.9204
- : selects all rows.
- 1 selects the second column.
The interview requires the high-risk probability as the risk score.
Your assignment
Implement the above steps yourself and run:
python local_inference.py
Once successful, change:
MODEL_VERSION = "1.1.0"
Then:
MODEL_VERSION = "1.2.0"
Observe whether the predictions and probabilities change across versions.

Do not modify the supplied model files.
Progress tracker
Phase	Status
Environment setup	✅ Completed
Local ONNX inference	🟡 In progress
SHA-256 model integrity verification	⏳ Next
Golden dataset validation	⏳
FastAPI and Pydantic	⏳
Dockerization	⏳
Release gate	⏳
Deployment and rollback	⏳
Prometheus	⏳
Once you share your inference output, we will implement SHA-256 model integrity verification, which is a mandatory startup requirement in the interview.


Avoid hardcoding the model version
Currently, you have:
MODEL_VERSION = "1.2.0"
Let's make it configurable through command-line arguments.

Add this import:
import argparse
Replace your hardcoded version with:
parser = argparse.ArgumentParser()

parser.add_argument(
    "--version",
    type=str,
    default="1.0.0",
    choices=["1.0.0", "1.1.0", "1.2.0"]
)

args = parser.parse_args()

MODEL_VERSION = args.version
Now you can execute:
python local_inference.py --version 1.0.0
python local_inference.py --version 1.1.0
python local_inference.py --version 1.2.0
This approach will also help when you implement gate.py and deploy.py.
2. Next step — SHA-256 model integrity verification
This is a mandatory interview requirement.

The README specifies that the service must verify the model fingerprint during startup and refuse to start if the fingerprint doesn't match.
Why do we need this?
Imagine the Data Science team delivers a model, but during deployment:
- The model becomes corrupted.
- An incorrect model version is downloaded.
- Someone accidentally replaces the model file.
- The artifact changes during transfer.
You want to detect this before serving predictions.

This is similar to verifying an artifact checksum in a DevOps pipeline.
How it works
       model_card.json             model.onnx
              │                        │
              ▼                        ▼
       Expected SHA-256         Calculate SHA-256
              │                        │
              └──────────┬─────────────┘
                         │
                      Compare
                         │
                 ┌───────┴───────┐
                MATCH         MISMATCH
                  │               │
             Load Model      Stop Execution
Step 1 — Import hashlib
Add the following import to local_inference.py:
import hashlib
hashlib is part of Python's standard library. No additional installation is required.
Step 2 — Create a checksum function
Add this function after your imports.
def calculate_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()
Understand each operation
Code	Purpose
hashlib.sha256()	Initialize SHA-256 computation
"""rb"""	Read the model as binary data
file.read(8192)	Read 8 KB at a time
"b"""""	Detect the end of the file
sha256.update(chunk)	Process each chunk
hexdigest()	Return the checksum as a hexadecimal string
Reading in chunks also works efficiently for large ML model artifacts.
Step 3 — Compare the checksums
Insert this block after reading model_card.json and before creating InferenceSession.
expected_sha256 = model_card["artifact"]["sha256"]

actual_sha256 = calculate_sha256(MODEL_PATH)

print("Expected SHA256:", expected_sha256)
print("Actual SHA256:", actual_sha256)

if expected_sha256 != actual_sha256:
    raise ValueError(
        f"Model integrity verification failed for {MODEL_VERSION}"
    )

print("Model integrity verification successful")
Your execution flow should now be:
Read model card
       ↓
Calculate SHA-256
       ↓
Verify SHA-256
       ↓
Load ONNX model
       ↓
Prepare input features
       ↓
Generate predictions
       ↓
Extract risk scores
Step 4 — Verify independently using PowerShell
You can also calculate the checksum directly.
Get-FileHash .\models\1.0.0\model.onnx -Algorithm SHA256
Compare this with:
(Get-Content .\models\1.0.0\model_card.json -Raw | ConvertFrom-Json).artifact.sha256
For version 1.0.0, the expected checksum is:
0960c52f8105da3477b915008a1769f44c5f07079ae24e2c015a62fe8437b922
PowerShell may display uppercase hexadecimal characters. The checksum is equivalent.
Step 5 — Test the failure scenario
Temporarily change the expected checksum variable in your Python script:
expected_sha256 = "invalid_checksum_for_testing"
Run:
python local_inference.py
Expected behaviour:
ValueError: Model integrity verification failed for 1.0.0
The model should never reach InferenceSession.

Restore the original checksum assignment after testing.

Do not modify the supplied model.onnx or model_card.json files.
3. What comes after checksum verification?
Our next topic will be Golden Dataset Validation.

You already have:
models/1.0.0/golden.jsonl
Each model version contains 127 known test cases with expected predictions.

We will validate:
- Every predicted label matches the expected label.
- Every risk score matches within an absolute tolerance of 0.0001.
- All 127 records pass.
There are three different types of validation in this interview.
Validation	Question answered
SHA-256 verification	Is this the expected model artifact?
Golden dataset validation	Is the model producing the expected predictions?
ROC AUC release gate	Is the model good enough to deploy?
Understanding these three distinctions is important for your MLOps interview.
Progress tracker
Phase	Status
Environment setup	✅ Completed
Local inference implementation	✅ Code reviewed
Dynamic model version selection	🟡 Current
SHA-256 verification	🟡 Current
Golden dataset validation	⏳ Next
Refactor into reusable Python functions	⏳
FastAPI and Pydantic	⏳
Dockerization	⏳
Release gate	⏳
Deployment and rollback	⏳
Prometheus monitoring	⏳
Terraform and CI/CD	⏳ Additional practice
Your current assignment: Implement the two code corrections and SHA-256 verification, then test all three model versions, including the checksum failure scenario.
Work locallyLocal


Ask for approval
GPT-6.3 Astra LightGPT-6.3 Astra Light    IDE context