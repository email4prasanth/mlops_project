# This is upto Golden Dataset Validation
import argparse
import json

import numpy as np

from local_inference import ROOT, load_model, predict

# Read the golden dataset
def read_golden_data(file_path):
    with open(file_path) as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    return records
# Validate predictions
def validate_golden(session, model_card, records):

    if len(records) != 127:
        raise ValueError("Expected 127 golden test cases")

    instances = [record["instance"] for record in records]

    expected_labels = np.array([
        record["expected"]["label"]
        for record in records
    ])

    expected_scores = np.array([
        record["expected"]["risk_score"]
        for record in records
    ])

    actual_labels, actual_scores = predict(
        session,
        model_card,
        instances
    )

    label_matches = actual_labels == expected_labels

    score_matches = np.isclose(
        actual_scores,
        expected_scores,
        atol=0.0001,
        rtol=0
    )

    passed = label_matches & score_matches

    print("Total cases:", len(records))
    print("Passed:", np.sum(passed))
    print("Failed:", np.sum(~passed))

    for index in np.where(~passed)[0]:
        print(
            f"Case {index + 1}: "
            f"Expected label={expected_labels[index]}, "
            f"Actual label={actual_labels[index]}, "
            f"Expected score={expected_scores[index]}, "
            f"Actual score={actual_scores[index]}"
        )

    return bool(np.all(passed))

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--version",
        default="1.0.0",
        choices=["1.0.0", "1.1.0", "1.2.0"]
    )

    args = parser.parse_args()

    model_dir = ROOT / "models" / args.version

    session, model_card = load_model(model_dir)

    records = read_golden_data(
        model_dir / "golden.jsonl"
    )

    print("Model Version:", args.version)

    success = validate_golden(
        session,
        model_card,
        records
    )

    if success:
        print("Golden validation PASSED")
        return 0

    print("Golden validation FAILED")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())