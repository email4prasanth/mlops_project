import argparse
import csv
import json
import math
from urllib.request import urlopen

from sklearn.metrics import roc_auc_score

from local_inference import ROOT, load_model, predict
import onnxruntime as ort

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
