# MLOps onsite exercise: put a model into production on EC2

**Time: 90 minutes.** Start with the first three sections (about 3 minutes): the story, a picture of the end result, and the plan. Then, during Part 0, read the sections on the kit, the model and the API. "The task, part by part" tells you exactly what to build; the two reference sections at the end are for when you need them.

## The situation

You are the MLOps engineer. The data science team has trained a small model that scores how likely it is that a bank account is being used to pass money through quickly (receive funds and move them on within the hour). They have handed you three versions of it: `1.0.0`, `1.1.0` and `1.2.0`.

Your job is everything around the model:

1. **Serve it.** Put the model behind a small web API, running in a Docker container on this EC2 instance.
2. **Decide which version may go live.** Write a release gate that tests a version and says "promote" or "block".
3. **Deploy safely.** Write a deploy script that uses the gate, switches versions, checks the result, and goes back to the previous version on its own if something is wrong.
4. **Watch it.** Expose metrics and write two alert rules for Prometheus.
5. **Explain it.** Write short notes on what you did and why.

You do not need data science knowledge. You must not retrain or change the model files. The model is tiny (under 50 KB, under a millisecond per prediction), so all your time goes into the engineering. All the data is synthetic.

## What you will have built

```text
                 python deploy.py <version>
                   1. run gate.py <version>          -> PROMOTE or BLOCK (stop here if BLOCK)
                   2. switch the container to <version>
                   3. run tools/validate_endpoint.py -> pass, or put the previous version back
                                   |
                                   v
 client --- POST /v1/predict --->  [ your container, port 8080 ]  ---> model.onnx (one version)
                                   |
                                   | GET /metrics, every 15 s
                                   v
                          [ Prometheus, port 9090 ]  ---> reads your observability/alerts.yml
```

## How to spend the 90 minutes

| Part | Time | Goal | Weight |
| --- | --- | --- | --- |
| 0. Read and run | 5 min | Read this page, run the model once | |
| 1. Serve | 30 min | The API, in a container, on port 8080, with model `1.0.0` | Matters most |
| 2. Gate | 15 min | `gate.py <version>` says promote or block, and why | Matters most |
| 3. Deploy | 20 min | A deploy script with automatic rollback | |
| 4. Alerts | 10 min | Two Prometheus alert rules | |
| 5. Notes | 5 min | `NOTES.md` | |

That is 85 minutes, leaving 5 spare. Work in order. If you run short of time, stop and write in `NOTES.md` what you would have done next: a clear plan earns credit.

---

## Your instance

Everything is installed and running. The interviewer gives you an SSH command and key; you can connect from your own laptop.

| What | Where | Notes |
| --- | --- | --- |
| This kit | `~/kit` | Put all your work here |
| Python 3.12 virtual environment | `~/venv` | Run `source ~/venv/bin/activate`. Has fastapi, uvicorn, pydantic, onnxruntime, numpy, prometheus-client and scikit-learn |
| Docker | `docker` | No `sudo` needed. `python:3.12-slim` is already pulled |
| Prometheus | http://localhost:9090 | Already running. Also reachable from your laptop at `http://<instance-ip>:9090` |
| Your service, once running | http://localhost:8080 | Also reachable from your laptop at `http://<instance-ip>:8080` |
| Editors | `vim`, `nano` | |

Internet access is available for documentation and packages.

## What is in the kit

| Path | What it is | Can you change it? |
| --- | --- | --- |
| `models/1.0.0/`, `models/1.1.0/`, `models/1.2.0/` | One folder per model version (see below) | **No** |
| `data/eval.csv` | 2,000 past cases with the correct answer known, which the models were not trained on | **No** |
| `data/sample_request.json` | One valid request body with two cases in it | **No** |
| `release_policy.json` | The rules a version must meet before it may serve traffic | **No** |
| `tools/validate_endpoint.py` | A checker that tests your running service against the API below | **No** |
| `service/app.py` | A starter skeleton for the service (FastAPI). Use it, change it, or ignore it | Yes |
| `service/requirements.txt` | Pinned Python packages, the same as in `~/venv` | Yes |
| `observability/alerts.yml` | An empty Prometheus rules file that Prometheus already reads | Yes |
| `CHECKSUMS.sha256` | Fingerprints of the files marked "No" | No |

We check that the "No" files are unchanged with `sha256sum -c CHECKSUMS.sha256`.

### Inside each model folder

| File | What it is |
| --- | --- |
| `model.onnx` | The model itself, in ONNX format. Load it with `onnxruntime` |
| `model_card.json` | The model's "spec sheet" from the data science team (see below) |
| `golden.jsonl` | 127 example inputs with the exact output this version must give. The checker uses them to prove your service runs the model correctly |

**`model_card.json`, the fields you will use:**

| Field | What it tells you |
| --- | --- |
| `model_name`, `model_version` | Name and version to report from your API |
| `artifact.file`, `artifact.sha256` | The model file and its SHA-256 fingerprint. If the file's fingerprint does not match, the file is not what the team shipped |
| `input.tensor_name`, `input.dtype`, `input.shape` | The model takes one input called `features`: a `float32` array with one row per case and 8 columns |
| `input.feature_order` | The 8 features: their **column position (`index`)**, name, type, and allowed `min` and `max` |
| `output` | What the model returns (see "The model in two minutes") |

The other fields (`training`, `validation_metrics`, `reference_stats`, `build`, `release_notes`) are the data science team's record of how the version was trained and what their pipeline reported about it.

**`golden.jsonl`** has one JSON object per line, an input and the output this version must give:

```json
{"instance": {"account_age_days": 320, "txn_count_24h": 7, "...": "..."}, "expected": {"label": 0, "risk_score": 0.038483}}
```

### `release_policy.json`, explained

```json
{
  "eval_dataset": "data/eval.csv",
  "label_column": "is_high_risk",
  "score": "probabilities[:, 1] from the ONNX model, with features in model_card feature_order",
  "min_roc_auc": 0.85,
  "max_roc_auc_drop_vs_current": 0.02
}
```

| Field | Meaning |
| --- | --- |
| `eval_dataset` | The data to test a version on |
| `label_column` | The column in that file with the correct answer: `1` = really was high risk, `0` = was not |
| `score` | Which model output to use as the score: the second column of `probabilities` |
| `min_roc_auc` | Rule 1: a version's ROC AUC on the eval data must be at least 0.85 |
| `max_roc_auc_drop_vs_current` | Rule 2: a version's ROC AUC may be at most 0.02 lower than the version that is live now |

ROC AUC is explained in Part 2.

## The model in two minutes

**Input:** one `float32` array named `features`, shape `[number of cases, 8]`. Each row is one case; each column is one feature, **in the order given by `index` in the model card**:

| Column | Feature | Type | Allowed range | Meaning |
| --- | --- | --- | --- | --- |
| 0 | `account_age_days` | int | 0 to 20,000 | Days since the account was opened |
| 1 | `txn_count_24h` | int | 0 to 10,000 | Transactions in the last 24 hours |
| 2 | `inbound_amount_24h` | float | 0 to 1,000,000,000 | Money received in the last 24 hours (INR) |
| 3 | `outbound_amount_24h` | float | 0 to 1,000,000,000 | Money sent out in the last 24 hours (INR) |
| 4 | `pct_outbound_within_1h` | float | 0 to 1 | Share of money received that was sent on within 1 hour |
| 5 | `unique_counterparties_7d` | int | 0 to 10,000 | Different accounts dealt with in the last 7 days |
| 6 | `night_txn_ratio` | float | 0 to 1 | Share of transactions between 00:00 and 05:00 IST |
| 7 | `kyc_tier` | int | 0 to 2 | 0 = full KYC, 1 = partial, 2 = minimal |

**Output:** two arrays.

- `label`: one number per case, `1` = high risk, `0` = low risk.
- `probabilities`: two numbers per case. The second one (`probabilities[:, 1]`) is the **risk score**, from 0 to 1.

**Try it now** (Part 0). From `~/kit`, with the venv active, run this in `python`:

```python
import json, numpy as np, onnxruntime as ort

card = json.load(open("models/1.0.0/model_card.json"))
sess = ort.InferenceSession("models/1.0.0/model.onnx")
names = [f["name"] for f in sorted(card["input"]["feature_order"], key=lambda f: f["index"])]
req = json.load(open("data/sample_request.json"))
x = np.array([[i[n] for n in names] for i in req["instances"]], dtype=np.float32)
label, proba = sess.run(None, {"features": x})
print(label, proba[:, 1].round(4))   # prints: [0 1] [0.0254 0.9204]
```

The first case is an old, quiet account (low risk). The second is a 9-day-old account moving almost everything it receives straight back out (high risk). Note how `x` is built: columns follow the model card's `index`, not the order of keys in the JSON.

## The API you must build

Your service listens on **port 8080** and has four endpoints:

| Method and path | What it does |
| --- | --- |
| `POST /v1/predict` | Scores 1 to 64 cases and returns a label and risk score for each, in the same order |
| `GET /v1/model` | Says which model is being served: name, version and the SHA-256 of the model file |
| `GET /healthz` | Returns `200` only when the model is loaded and its fingerprint has been checked |
| `GET /metrics` | Prometheus metrics in the standard text format |

**`POST /v1/predict` example.** Request (this is `data/sample_request.json`, shortened):

```json
{"instances": [
  {"account_age_days": 3650, "txn_count_24h": 2, "inbound_amount_24h": 15000.0, "outbound_amount_24h": 4000.0,
   "pct_outbound_within_1h": 0.02, "unique_counterparties_7d": 3, "night_txn_ratio": 0.0, "kyc_tier": 0},
  {"account_age_days": 9, "...": "..."}
]}
```

Response (numbers shortened):

```json
{"model_name": "txn-risk-scorer", "model_version": "1.0.0",
 "predictions": [{"label": 0, "risk_score": 0.0254}, {"label": 1, "risk_score": 0.9204}]}
```

**`GET /v1/model` example:**

```json
{"model_name": "txn-risk-scorer", "model_version": "1.0.0", "sha256": "0960c52f...b922"}
```

**Rules your API must follow:**

1. **Correct answers.** For the version you serve, every case in that version's `golden.jsonl` must get the same label and a risk score within 0.0001.
2. **Reject bad input with a `4xx` error** (we suggest `422`). Never answer bad input with `200` (a guess) or `5xx` (a crash). Bad input means any of these:
   - a feature is missing, or there is a field that is not one of the 8 features;
   - a value has the wrong type (for example text where a number should be);
   - a value is outside the allowed range in the table above;
   - `instances` is empty, has more than 64 cases, or is not a list;
   - the body is not valid JSON.
3. **Optional:** if a request has an `X-Request-ID` header, send the same header back on the response.

## The task, part by part

### Part 0: read and run the model (5 minutes)

Read the sections above and run the "Try it now" snippet. Nothing to hand in.

### Part 1: serve the model in a container (30 minutes)

**Goal:** the API above, running in a Docker container on port 8080, serving model `1.0.0`.

**Requirements:**

1. It meets the API contract above.
2. **Fingerprint check at startup.** When the service starts, it computes the SHA-256 of the model file and compares it with `artifact.sha256` in the model card. If they differ, the service must refuse to start (not start and serve anyway).
3. **Metrics.** `/metrics` exposes at least: the number of requests, how long requests take, and the number of predictions per label (how many `0`s and how many `1`s).
4. **Container.** It runs in Docker, on port 8080 of the instance, and restarts by itself if it crashes. Make it easy to see which model version is running.

**Done when** this passes with no `FAIL` lines:

```bash
cd ~/kit && python tools/validate_endpoint.py --base-url http://localhost:8080
```

**Suggested approach:** get the service working directly on the instance first, then put it in a container. The skeleton's top comment shows how to run it without Docker:

```bash
cd ~/kit/service && MODEL_DIR=~/kit/models/1.0.0 ~/venv/bin/uvicorn app:app --host 0.0.0.0 --port 8080
```

How the container gets the model file is your choice. Be ready to explain it.

### Part 2: write a release gate (15 minutes)

**Goal:** a script, `gate.py <version>`, that decides whether that model version may go live.

**What it must do:**

1. **Measure the version's quality.** Run the version's model on every row of `data/eval.csv` and work out its ROC AUC from the risk scores and the correct answers (the `is_high_risk` column).
2. **Apply both rules in `release_policy.json`:** at least 0.85, and no more than 0.02 below the version that is live now. "Live now" is the version your running service reports at `/v1/model` (accepting it as an argument is fine too). If nothing is live yet, only the first rule applies.
3. **Print one clear line** with the verdict and the reason, for example `PROMOTE 1.1.0: ...` or `BLOCK 1.2.0: ...`.
4. **Exit with code 0 to promote and 1 to block**, so other scripts (your deploy script in Part 3) can act on the result.

**Then run it** for `1.1.0` and `1.2.0` and keep the output for your notes.

**ROC AUC in plain words.** Take one case that really was high risk and one that really was not, at random. ROC AUC is the chance that the model gives the high-risk one the higher score. 0.5 means the model is guessing; 1.0 means it always ranks them right. scikit-learn's `roc_auc_score(true_labels, scores)` (installed in `~/venv`) computes it.

**Example of rule 2:** if the live version scores 0.91 and a new version scores 0.88, the drop is 0.03, which is more than 0.02, so the new version is blocked even though it is above 0.85.

### Part 3: write a deploy script with automatic rollback (20 minutes)

**Goal:** `deploy.sh <version>` or `deploy.py <version>`, which moves the running service to another model version safely.

**What it must do, in this order:**

1. Run your gate for the version. If the gate blocks it, stop, change nothing, and say what is still live.
2. Switch the running container to the new version, keeping a way to get the previous version back.
3. Run `tools/validate_endpoint.py` against the new version.
4. If the checker fails, put the previous version back automatically and say so. If it passes, report what is now live.

**Then use it** to move to the best version that passes the gate.

**Done when** the right version is live, the script refuses a version the gate blocks, and you can show the rollback working (for example, break the service on purpose, deploy, and watch the previous version come back).

**Tips:** the checker exits with `0` when nothing fails, so your script can use its exit code. `--requests 50 --quiet` makes it faster and shorter. A few seconds of downtime during the switch is acceptable here.

### Part 4: add two alert rules (10 minutes)

**How Prometheus is set up for you:** it runs in Docker on the instance and every 15 seconds reads `http://localhost:8080/metrics` under the job name `txn-risk-scorer`. It loads alert rules from your `~/kit/observability/alerts.yml`.

**Goal:** add two rules to that file.

1. **Service health:** fires when the service is not working.
2. **Model behaviour:** fires when what the model is outputting looks wrong, even though the service itself is up.

Choose your own thresholds and add a short comment saying why you chose them.

**Rule file format** (fill in your own name, expression and timings):

```yaml
groups:
  - name: txn-risk-scorer
    rules:
      - alert: SomethingIsWrong
        expr: <your PromQL expression>
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "One line a person on call can act on"
```

**Load and check your rules:**

```bash
curl -X POST http://localhost:9090/-/reload      # Prometheus re-reads alerts.yml; expect HTTP 200
```

Then open `http://<instance-ip>:9090/alerts` (or `http://localhost:9090/api/v1/rules`) and confirm both rules appear.

### Part 5: write your notes (5 minutes)

Create `~/kit/NOTES.md` with:

1. Which version is live now.
2. For each version you tried, promoted or blocked, and why (use your gate's output).
3. The three things you would do next with another day, most important first.

Half a page is enough.

## At the end

You put all your work under `~/kit`: `service/`, `gate.py`, your deploy script, `observability/alerts.yml` and `NOTES.md`.

Then, for 15 minutes, we:

1. run `tools/validate_endpoint.py` against your instance;
2. run your `gate.py` for `1.1.0` and `1.2.0`;
3. look at which version is live, your metrics and your alert rules;
4. read your files and ask you about your choices.

## Ground rules

- **Any language and framework** is fine, as long as the service meets the API contract. The skeleton uses FastAPI because it is quick.
- **Documentation, web search and any AI assistant** (Claude, ChatGPT or another) are allowed. You must be able to explain, and change, any line of your work when we ask.
- **Do not change** anything under `models/` or `data/`, or the other files marked "No" above.
- **Ask the interviewer** whenever something is unclear. If you think this brief has a mistake, say so.

## Reference: the checker (`tools/validate_endpoint.py`)

It treats your service as a black box and runs these checks, printing `PASS`, `FAIL` or `WARN` for each:

| Check | What it means |
| --- | --- |
| `GET /healthz returns 200` | The service says it is healthy |
| `GET /v1/model returns model identity` | Name and version are reported; the checker then uses that version's golden file |
| `Served model sha256 matches the model card` | The fingerprint you report matches the card |
| `Prediction response schema` | Responses have the right fields and types |
| `Golden set matches within 0.0001` | All 127 golden cases are right, sent in batches of 1 to 64 |
| `X-Request-ID is echoed (optional)` | Optional; only ever a `WARN` |
| `Invalid input is rejected with 4xx` | 10 kinds of bad input, as listed under the API rules |
| `NaN and Infinity are rejected with 4xx (bonus)` | A bonus input check; only ever a `WARN` |
| `Metrics endpoint serves Prometheus exposition format` | `/metrics` is in Prometheus text format. It does not check metric names; we look at those ourselves |
| `Light load: p95 under 300 ms` | 100 requests, 8 at a time: no errors, and 95% answered within 300 ms |

Useful options: `--quiet` (only failures and the summary), `--requests N` (size of the load test; `0` skips it), `--json-report report.json`. The exit code is `0` when there is no `FAIL`.

## Reference: if you get stuck

| Problem | What to try |
| --- | --- |
| `docker: permission denied` | Disconnect and reconnect SSH, or run `newgrp docker` |
| `address already in use` on port 8080 | Something is already on 8080: stop your development `uvicorn`, or check `docker ps` |
| Prometheus shows the target as down | Your service must answer on port 8080 of the instance itself (`curl localhost:8080/metrics`). Prometheus runs on the instance's network |
| Many golden cases are wrong | Compare how you build the input array with the "Try it now" snippet |
| Bad input gets a `5xx` | Your code is crashing on it. Read the error in the service log (`docker logs <container>`, or the terminal if you run `uvicorn` directly) |
| Reload returns an error or a rule is missing | `docker exec observability-prometheus-1 promtool check rules /etc/prometheus/rules/alerts.yml` shows YAML or PromQL mistakes |
| Anything else | Ask the interviewer. Asking is expected |
