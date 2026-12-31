#!/usr/bin/env python3
"""Black-box validator for the txn-risk-scorer inference service.

Checks a running deployment against the API contract in README.md:
health, model identity and checksum, prediction correctness against the
golden set for the deployed version, input validation, the metrics endpoint
and latency under light load. Request-id propagation is optional and only
produces a warning.

Standard library only (Python 3.9+). Exit code is 0 when nothing FAILs,
so you can use it as a post-deploy gate in your pipeline.

Examples:
    python tools/validate_endpoint.py --base-url http://localhost:8080
    python tools/validate_endpoint.py --base-url http://localhost:8080 --requests 0 --quiet

The interviewer runs this same script against your instance at the end.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PASS, FAIL, WARN = "PASS", "FAIL", "WARN"
SCORE_TOLERANCE = 1e-4
MAX_BATCH = 64


class Result:
    def __init__(self) -> None:
        self.rows: List[Tuple[str, str, str]] = []

    quiet = False

    def add(self, status: str, check: str, detail: str = "") -> None:
        self.rows.append((status, check, detail))
        if not self.quiet or status != PASS:
            print(f"[{status}] {check}" + (f" - {detail}" if detail else ""), flush=True)

    @property
    def failed(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == FAIL)

    @property
    def warned(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == WARN)


def http(method: str, url: str, body: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None,
         timeout: float = 5.0) -> Tuple[int, Dict[str, str], bytes, float]:
    """Return (status, headers, body, elapsed_ms). Status 0 means no HTTP response."""
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.headers.items()}, data, (time.perf_counter() - start) * 1000
    except urllib.error.HTTPError as err:
        data = err.read()
        return err.code, {k.lower(): v for k, v in err.headers.items()}, data, (time.perf_counter() - start) * 1000
    except Exception as err:  # connection refused, timeout, DNS, TLS
        return 0, {}, str(err).encode(), (time.perf_counter() - start) * 1000


def post_json(base: str, path: str, payload: Any, timeout: float, extra_headers: Optional[Dict[str, str]] = None,
              raw: Optional[bytes] = None):
    headers = {"Content-Type": "application/json"}
    headers.update(extra_headers or {})
    body = raw if raw is not None else json.dumps(payload).encode()
    return http("POST", base + path, body, headers, timeout)


def load_golden(kit_root: Path, version: str) -> Optional[List[dict]]:
    path = kit_root / "models" / version / "golden.jsonl"
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def check_health(base: str, timeout: float, res: Result) -> bool:
    status, _, body, _ = http("GET", base + "/healthz", timeout=timeout)
    if status == 200:
        res.add(PASS, "GET /healthz returns 200")
    else:
        res.add(FAIL, "GET /healthz returns 200", f"got {status or 'no response'}: {body[:120]!r}")
        return False
    return True


def check_model_identity(base: str, kit_root: Path, timeout: float, res: Result) -> Optional[str]:
    status, _, body, _ = http("GET", base + "/v1/model", timeout=timeout)
    if status != 200:
        res.add(FAIL, "GET /v1/model returns 200", f"got {status}")
        return None
    try:
        info = json.loads(body)
        version, sha = info["model_version"], info["sha256"]
        name = info["model_name"]
    except Exception:
        res.add(FAIL, "GET /v1/model has model_name, model_version, sha256", f"body: {body[:200]!r}")
        return None
    res.add(PASS, "GET /v1/model returns model identity", f"{name} {version}")
    card_path = kit_root / "models" / version / "model_card.json"
    if not card_path.exists():
        res.add(FAIL, "Served version exists in the kit", f"no {card_path}")
        return version
    expected = json.loads(card_path.read_text())["artifact"]["sha256"]
    if sha == expected:
        res.add(PASS, "Served model sha256 matches the model card")
    else:
        res.add(FAIL, "Served model sha256 matches the model card", f"served {sha[:16]}..., card {expected[:16]}...")
    return version


def validate_prediction_body(body: bytes, n: int, version: Optional[str]) -> Tuple[Optional[List[dict]], str]:
    try:
        data = json.loads(body)
    except Exception:
        return None, "response is not JSON"
    preds = data.get("predictions")
    if not isinstance(preds, list) or len(preds) != n:
        return None, f"expected {n} predictions, got {type(preds).__name__} of len {len(preds) if isinstance(preds, list) else '-'}"
    if version and data.get("model_version") != version:
        return None, f"model_version in response {data.get('model_version')!r} != /v1/model {version!r}"
    for p in preds:
        if not isinstance(p, dict) or p.get("label") not in (0, 1):
            return None, f"bad label in {p!r}"
        score = p.get("risk_score")
        if not isinstance(score, (int, float)) or not 0.0 <= float(score) <= 1.0:
            return None, f"bad risk_score in {p!r}"
    return preds, ""


def check_golden(base: str, golden: List[dict], version: Optional[str], timeout: float, res: Result) -> None:
    mismatches: List[str] = []
    checked = 0
    i = 0
    batch_sizes = [1, 7, 16, 32, MAX_BATCH]
    b = 0
    while i < len(golden):
        size = batch_sizes[b % len(batch_sizes)]
        b += 1
        chunk = golden[i:i + size]
        i += size
        status, _, body, _ = post_json(base, "/v1/predict", {"instances": [g["instance"] for g in chunk]}, timeout)
        if status != 200:
            res.add(FAIL, "Golden set predictions", f"HTTP {status} for a batch of {len(chunk)}: {body[:160]!r}")
            return
        preds, err = validate_prediction_body(body, len(chunk), version)
        if preds is None:
            res.add(FAIL, "Prediction response schema", err)
            return
        for g, p in zip(chunk, preds):
            checked += 1
            exp = g["expected"]
            diff = abs(float(p["risk_score"]) - exp["risk_score"])
            near_threshold = abs(exp["risk_score"] - 0.5) < SCORE_TOLERANCE
            if diff > SCORE_TOLERANCE or (p["label"] != exp["label"] and not near_threshold):
                mismatches.append(f"expected {exp}, got {{'label': {p['label']}, 'risk_score': {p['risk_score']}}}")
    res.add(PASS, "Prediction response schema")
    if mismatches:
        res.add(FAIL, f"Golden set matches within {SCORE_TOLERANCE}",
                f"{len(mismatches)}/{checked} rows differ; first: {mismatches[0]}")
    else:
        res.add(PASS, f"Golden set matches within {SCORE_TOLERANCE}", f"{checked} rows, mixed batch sizes")


def check_request_id(base: str, golden: List[dict], timeout: float, res: Result) -> None:
    rid = f"validator-{uuid.uuid4()}"
    status, headers, _, _ = post_json(base, "/v1/predict", {"instances": [golden[0]["instance"]]}, timeout,
                                      {"X-Request-ID": rid})
    if status == 200 and headers.get("x-request-id") == rid:
        res.add(PASS, "X-Request-ID is echoed (optional)")
    else:
        res.add(WARN, "X-Request-ID is echoed (optional)", f"sent {rid}, got {headers.get('x-request-id')!r}")


def check_validation(base: str, golden: List[dict], timeout: float, res: Result) -> None:
    good = dict(golden[0]["instance"])

    def variant(**changes: Any) -> dict:
        inst = dict(good)
        for k, v in changes.items():
            if v is _DROP:
                inst.pop(k, None)
            else:
                inst[k] = v
        return {"instances": [inst]}

    nan_body = json.dumps({"instances": [dict(good, night_txn_ratio=float("nan"))]}).encode()  # emits NaN
    inf_body = json.dumps({"instances": [dict(good, inbound_amount_24h=float("inf"))]}).encode()  # emits Infinity
    cases = [
        ("missing field", variant(kyc_tier=_DROP), None),
        ("unknown field", variant(acount_age_days=10), None),
        ("wrong type", variant(txn_count_24h="abc"), None),
        ("negative amount", variant(inbound_amount_24h=-1.0), None),
        ("ratio above 1", variant(pct_outbound_within_1h=1.5), None),
        ("kyc_tier out of range", variant(kyc_tier=3), None),
        ("empty instances", {"instances": []}, None),
        (f"batch over {MAX_BATCH}", {"instances": [good] * (MAX_BATCH + 1)}, None),
        ("instances not a list", {"instances": good}, None),
        ("malformed JSON", None, b'{"instances": [ {"account_age_days": 1,'),
    ]
    bad: List[str] = []
    for name, payload, raw in cases:
        status, _, body, _ = post_json(base, "/v1/predict", payload, timeout, raw=raw)
        if not 400 <= status < 500:
            bad.append(f"{name}: HTTP {status or 'no response'}")
    if bad:
        res.add(FAIL, "Invalid input is rejected with 4xx", "; ".join(bad))
    else:
        res.add(PASS, "Invalid input is rejected with 4xx", f"{len(cases)} cases")

    # Bonus: NaN and Infinity. Python's json accepts them; some frameworks then fail while echoing them back.
    bonus = []
    for name, raw in (("NaN value", nan_body), ("Infinity value", inf_body)):
        status, _, _, _ = post_json(base, "/v1/predict", None, timeout, raw=raw)
        if not 400 <= status < 500:
            bonus.append(f"{name}: HTTP {status or 'no response'}")
    if bonus:
        res.add(WARN, "NaN and Infinity are rejected with 4xx (bonus)", "; ".join(bonus))
    else:
        res.add(PASS, "NaN and Infinity are rejected with 4xx (bonus)")


class _Drop:
    pass


_DROP = _Drop()


def check_metrics(url: str, timeout: float, res: Result) -> None:
    status, headers, body, _ = http("GET", url, timeout=timeout)
    if status != 200:
        res.add(FAIL, "Metrics endpoint serves Prometheus exposition format", f"{url} returned {status or 'no response'}")
        return
    text = body.decode(errors="replace")
    ctype = headers.get("content-type", "")
    if ("text/plain" in ctype or "openmetrics" in ctype) and "# TYPE" in text:
        series = sum(1 for line in text.splitlines() if line and not line.startswith("#"))
        res.add(PASS, "Metrics endpoint serves Prometheus exposition format", f"{series} samples")
    else:
        res.add(FAIL, "Metrics endpoint serves Prometheus exposition format", f"content-type {ctype!r}")


def check_load(base: str, golden: List[dict], n: int, concurrency: int, p95_budget_ms: float, timeout: float,
               res: Result) -> Dict[str, float]:
    rng = random.Random(42)
    payloads = [json.dumps({"instances": [rng.choice(golden)["instance"]]}).encode() for _ in range(n)]

    def one(body: bytes) -> Tuple[int, float]:
        status, _, _, ms = http("POST", base + "/v1/predict", body, {"Content-Type": "application/json"}, timeout)
        return status, ms

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(one, payloads))
    wall = time.perf_counter() - start
    lat = sorted(ms for _, ms in results)
    errors = sum(1 for s, _ in results if s != 200)

    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, max(0, math.ceil(p * len(lat)) - 1))]

    summary = {"requests": n, "concurrency": concurrency, "errors": errors, "rps": round(n / wall, 1),
               "p50_ms": round(pct(0.50), 1), "p95_ms": round(pct(0.95), 1), "p99_ms": round(pct(0.99), 1),
               "mean_ms": round(statistics.mean(lat), 1)}
    detail = (f"{n} requests, concurrency {concurrency}, {summary['rps']} req/s, p50 {summary['p50_ms']} ms, "
              f"p95 {summary['p95_ms']} ms, p99 {summary['p99_ms']} ms, errors {errors}")
    if errors:
        res.add(FAIL, "Light load: no errors", detail)
    elif summary["p95_ms"] > p95_budget_ms:
        res.add(FAIL, f"Light load: p95 under {p95_budget_ms:.0f} ms (client side)", detail)
    else:
        res.add(PASS, f"Light load: p95 under {p95_budget_ms:.0f} ms (client side)", detail)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True, help="e.g. http://1.2.3.4:8080 (no trailing slash)")
    parser.add_argument("--kit-root", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="root of the starter kit (default: this script's parent folder)")
    parser.add_argument("--metrics-url", help="defaults to <base-url>/metrics")
    parser.add_argument("--requests", type=int, default=100, help="load test request count (0 to skip)")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--p95-budget-ms", type=float, default=300.0,
                        help="client-side p95 budget in milliseconds")
    parser.add_argument("--timeout", type=float, default=5.0, help="per-request timeout in seconds")
    parser.add_argument("--json-report", type=Path, help="write results as JSON")
    parser.add_argument("--quiet", action="store_true", help="print only failures and the summary")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    res = Result()
    res.quiet = args.quiet
    if not args.quiet:
        print(f"Validating {base} with kit {args.kit_root}\n", flush=True)

    load_summary: Dict[str, float] = {}
    version: Optional[str] = None
    if check_health(base, args.timeout, res):
        version = check_model_identity(base, args.kit_root, args.timeout, res)
        golden = load_golden(args.kit_root, version) if version else None
        if not golden:
            res.add(FAIL, "Golden set available for the served version", f"none for {version!r}")
        else:
            check_golden(base, golden, version, args.timeout, res)
            check_request_id(base, golden, args.timeout, res)
            check_validation(base, golden, args.timeout, res)
            check_metrics(args.metrics_url or base + "/metrics", args.timeout, res)
            if args.requests > 0:
                load_summary = check_load(base, golden, args.requests, args.concurrency, args.p95_budget_ms,
                                          args.timeout, res)

    passed = sum(1 for s, _, _ in res.rows if s == PASS)
    print(("" if args.quiet else "\n") + f"Summary: {passed} passed, {res.failed} failed, {res.warned} warnings")
    if args.json_report:
        args.json_report.write_text(json.dumps({
            "base_url": base, "model_version": version, "passed": passed, "failed": res.failed,
            "warnings": res.warned, "load": load_summary,
            "checks": [{"status": s, "check": c, "detail": d} for s, c, d in res.rows],
        }, indent=2) + "\n")
    return 1 if res.failed else 0


if __name__ == "__main__":
    sys.exit(main())
