# This is upto the step  SHA-256 model integrity verification
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

import argparse
parser = argparse.ArgumentParser()

import hashlib

parser.add_argument(
    "--version",
    type=str,
    default="1.0.0",
    choices=["1.0.0", "1.1.0", "1.2.0"]
)

args = parser.parse_args()

# Define model paths
ROOT = Path(__file__).resolve().parent
MODEL_VERSION = args.version
MODEL_DIR = ROOT / "models" / MODEL_VERSION
MODEL_PATH = MODEL_DIR / "model.onnx"
MODEL_CARD_PATH = MODEL_DIR / "model_card.json"
SAMPLE_REQUEST_PATH = ROOT / "data" / "sample_request.json"

def calculate_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

# Read the model card
with open(MODEL_CARD_PATH) as file:
    model_card = json.load(file)

print("Model Name:", model_card["model_name"])
print("Model Version:", model_card["model_version"])
print("Input:", model_card["input"]["tensor_name"])
print("Data Type:", model_card["input"]["dtype"])
print("Shape:", model_card["input"]["shape"])

# Compare the checksums
expected_sha256 = model_card["artifact"]["sha256"]
# expected_sha256 = "invalid_checksum_for_testing"

actual_sha256 = calculate_sha256(MODEL_PATH)

print("Expected SHA256:", expected_sha256)
print("Actual SHA256:", actual_sha256)

if expected_sha256 != actual_sha256:
    raise ValueError(
        f"Model integrity verification failed for {MODEL_VERSION}"
    )

print("Model integrity verification successful")

# Load the ONNX model
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

print("Model loaded successfully")

# Inspect model inputs and outputs
for input_info in session.get_inputs():
    print("Input Name:", input_info.name)
    print("Input Shape:", input_info.shape)
    print("Input Type:", input_info.type)

for output_info in session.get_outputs():
    print("Output Name:", output_info.name)
    print("Output Shape:", output_info.shape)
    print("Output Type:", output_info.type)

# Read sample request
with open(SAMPLE_REQUEST_PATH) as file:
    request = json.load(file)

instances = request["instances"]

print("Number of records:", len(instances))
print(instances)

# Extract feature order, This is a particularly important MLOps concept.
feature_order = sorted(
    model_card["input"]["feature_order"],
    key=lambda feature: feature["index"]
)

feature_names = [
    feature["name"]
    for feature in feature_order
]

print("Feature Names:", feature_names)

# Convert JSON into a NumPy array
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

# Generate predictions
input_name = model_card["input"]["tensor_name"]

labels, probabilities = session.run(
    None,
    {input_name: features}
)

print("Labels:", labels)
print("Probabilities:", probabilities)

# Extract risk scores
risk_scores = probabilities[:, 1]

print("Risk Scores:", risk_scores.round(4))

# Test the failure scenario
