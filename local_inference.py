# This is upto the step  SHA-256 model integrity verification
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

import argparse
parser = argparse.ArgumentParser()

import hashlib

# Define model paths
ROOT = Path(__file__).resolve().parent
SAMPLE_REQUEST_PATH = ROOT / "data" / "sample_request.json"

def calculate_sha256(file_path: Path) -> str:
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(8192), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

def load_model(model_dir: Path):
    model_path = model_dir / "model.onnx"
    model_card_path = model_dir / "model_card.json"

    with open(model_card_path) as file:
        model_card = json.load(file)

    expected_sha256 = model_card["artifact"]["sha256"]
    actual_sha256 = calculate_sha256(model_path)

    if expected_sha256 != actual_sha256:
        raise ValueError("Model integrity verification failed")

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"]
    )

    return session, model_card

def predict(session, model_card, instances):

    feature_order = sorted(
        model_card["input"]["feature_order"],
        key=lambda feature: feature["index"]
    )

    feature_names = [
        feature["name"]
        for feature in feature_order
    ]

    features = np.array(
        [
            [instance[name] for name in feature_names]
            for instance in instances
        ],
        dtype=np.float32
    )

    input_name = model_card["input"]["tensor_name"]

    labels, probabilities = session.run(
        ["label", "probabilities"],
        {input_name: features}
    )

    risk_scores = probabilities[:, 1]

    return labels, risk_scores

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        default="1.0.0",
        choices=["1.0.0", "1.1.0", "1.2.0"]
    )

    args = parser.parse_args()

    model_dir = ROOT / "models" / args.version
    sample_request_path = ROOT / "data" / "sample_request.json"

    session, model_card = load_model(model_dir)

    with open(sample_request_path) as file:
        request = json.load(file)

    labels, risk_scores = predict(
        session,
        model_card,
        request["instances"]
    )

    print("Model Version:", model_card["model_version"])
    print("Labels:", labels)
    print("Risk Scores:", risk_scores.round(4))


if __name__ == "__main__":
    main()