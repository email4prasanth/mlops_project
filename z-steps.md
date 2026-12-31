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
Then we will proceed to Phase 3 — Writing your first local ONNX inference script, where you will learn how to load the model, prepare input features, execute predictions and interpret risk scores, line by line.