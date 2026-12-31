import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

# Define model paths
ROOT = Path(__file__).resolve().parent
MODEL_VERSION = "1.0.0"
MODEL_DIR = ROOT / "models" / MODEL_VERSION
MODEL_PATH = MODEL_DIR / "model.onnx"
MODEL_CARD_PATH = MODEL_DIR / "model_card.json"
SAMPLE_REQUEST_PATH = ROOT / "data" / "sample_request.json"

# Read the model card
with open(MODEL_CARD_PATH) as file:
    model_card = json.load(file)

print("Model Name:", model_card["model_name"])
print("Model Version:", model_card["model_version"])
print("Input:", model_card["input"]["tensor_name"])
print("Data Type:", model_card["input"]["dtype"])
print("Shape:", model_card["input"]["shape"])
