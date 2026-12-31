# Understanding the transaction risk scorer

[Follow the local implementation guide](z-steps.md) · [Read the baseline model card](models/1.0.0/model_card.json) · [Interview requirements](README.md)

The synthetic `txn-risk-scorer` estimates whether an account receives funds and moves them on within an hour. Version `1.0.0` is the baseline. The exercise supplies three trained versions for inference and testing.

## What each file tells you

| File | Question it answers |
| --- | --- |
| `models/<version>/model.onnx` | Which trained computation will run? |
| `model_card.json` | Which bytes, inputs and outputs should this version have? |
| `golden.jsonl` | What should this exact version predict for 127 known inputs? |
| `data/sample_request.json` | Can I score two example accounts? |
| `data/eval.csv` | How well does the model rank 2,000 labeled cases? |
| `release_policy.json` | Which quality thresholds apply to promotion? |
| `CHECKSUMS.sha256` | Have any protected kit files changed? |

ONNX stands for **Open Neural Network Exchange**. ONNX Runtime loads the exported model into an `InferenceSession`. Reuse the session across batches so the model loads once per process.

## From a model file to a risk score

```text
Model card + ONNX bytes -> verify checksum -> create session
Account records -> order features -> float32 matrix -> session.run()
                                                    -> label
                                                    -> probabilities[:, 1]
```

### Artifact integrity

The baseline file is 33,111 bytes. Its expected SHA-256 is recorded in `artifact.sha256`.

```text
0960c52f8105da3477b915008a1769f44c5f07079ae24e2c015a62fe8437b922
```

`calculate_sha256()` reads binary chunks of 8,192 bytes and produces one digest for the whole file. `load_model()` compares it with the trusted card before creating a session. A mismatch stops startup. Matching bytes alone say nothing about prediction quality.

### Input contract

The input tensor `features` has shape `[batch, 8]`. Each row represents one account. Sort the card entries by `index` and retrieve values by feature name. JSON key order can change without changing the meaning of the request.

| Index | Feature | API type | Inclusive range | Meaning |
| ---: | --- | --- | --- | --- |
| 0 | `account_age_days` | int | 0–20,000 | Days since opening |
| 1 | `txn_count_24h` | int | 0–10,000 | Transactions in 24 hours |
| 2 | `inbound_amount_24h` | float | 0–1,000,000,000 | Credits in INR |
| 3 | `outbound_amount_24h` | float | 0–1,000,000,000 | Debits in INR |
| 4 | `pct_outbound_within_1h` | float | 0–1 | Share moved out within an hour |
| 5 | `unique_counterparties_7d` | int | 0–10,000 | Distinct counterparties in seven days |
| 6 | `night_txn_ratio` | float | 0–1 | Share between midnight and 05:00 IST |
| 7 | `kyc_tier` | int | 0–2 | 0 full, 1 partial, 2 minimal |

The future API must reject invalid types, missing or extra fields and out-of-range values with a 4xx response. Clamping changes the submitted values. After validation, NumPy converts **all eight columns** to `float32` for ONNX.

### Output contract

| Tensor | Type | Shape | Interpretation |
| --- | --- | --- | --- |
| `label` | `int64` | `[batch]` | Model's chosen class, 0 low risk or 1 high risk |
| `probabilities` | `float32` | `[batch, 2]` | Column 0 gives low-risk probability and column 1 gives high-risk probability |

The card records a decision threshold of 0.5 and describes the label as the class with the highest probability. Return the model's label directly. In `probabilities[:, 1]`, the colon selects every row and the index selects the second column.

For the two [sample accounts](data/sample_request.json), version `1.0.0` should produce the following rounded results.

| Account | Label | Risk score |
| --- | ---: | ---: |
| Long-established account with little activity | 0 | 0.0254 |
| Nine-day-old account moving most receipts quickly | 1 | 0.9204 |

## Why split inference into functions?

| Function | Responsibility |
| --- | --- |
| `calculate_sha256(path)` | Compute the artifact fingerprint |
| `load_model(model_dir)` | Check identity and integrity, then return the session and card |
| `predict(session, model_card, instances)` | Prepare a batch and return labels and unrounded scores |
| `main()` | Parse `--version`, run a sample and print results |

The `if __name__ == "__main__"` guard keeps command-line work out of imports. This lets `golden_validation.py` reuse inference without parsing arguments twice or running the sample request first.

## How golden validation works

A JSON request is one document. A JSONL file contains one independent JSON document per line. Parse each nonblank line with `json.loads(line)`. The first [baseline golden case](models/1.0.0/golden.jsonl) becomes this ordered row.

```text
[320, 7, 25360.88, 7967.25, 0.052, 5, 0.098, 1]
```

Its expected label is `0` and its expected risk score is `0.038483`.

| Actual label | Actual score | Absolute error | Verdict |
| ---: | ---: | ---: | --- |
| 0 | 0.038500 | 0.000017 | Pass |
| 1 | 0.038500 | 0.000017 | Fail on label |
| 0 | 0.039000 | 0.000517 | Fail on score |

1. Pair each version with its own golden file. Verify the count is exactly 127.
2. Predict in file order and check for one label and one score per row.
3. Require exact label equality. Compare unrounded scores with `np.isclose(..., atol=0.0001, rtol=0)`. Zero relative tolerance keeps the allowed error fixed.
4. Combine both Boolean arrays with `&`. Report each failing case and exit with code `1` on failure or `0` on success.

Direct ONNX inference can process all 127 rows together. The later HTTP checker sends batches of 1–64 and also checks the service contract.

## What a passing result proves

| Check | Evidence |
| --- | --- |
| SHA-256 | The artifact matches the card |
| Golden validation | The inference code reproduces known predictions |
| Release gate, later | The candidate ranks labeled examples well enough to deploy |

A model can faithfully reproduce poor predictions. The [release policy](release_policy.json) requires ROC AUC of at least 0.85 on [eval.csv](data/eval.csv) and a drop of at most 0.02 from the live version on that same dataset. With no live version, only the minimum applies.

## Baseline reference

The training team used a `GradientBoostingClassifier` with 60 estimators, maximum depth 3 and learning rate 0.1. The training set contained 20,000 synthetic rows with 13.79% positives. On a separate 5,000-row validation split, the card reports ROC AUC 0.9019, precision 0.7754 and recall 0.7504. Compute release metrics separately on the supplied evaluation data.

The export used Python 3.13.18, scikit-learn 1.9.1, skl2onnx 1.20.0 and ONNX 1.23.2, with opsets 17 and `ai.onnx.ml` 3. The card lists ONNX Runtime 1.32.0 for testing. The interview environment uses Python 3.12.

Selected training statistics provide context for typical values. The API limits above still govern validation.

| Feature | Mean | Median | 99th percentile |
| --- | ---: | ---: | ---: |
| Account age in days | 709.4 | 448 | 4,421.03 |
| Transactions in 24 hours | 6.7 | 6 | 29 |
| Inbound INR | 47,554 | 21,886.15 | 618,493 |
| Share moved within an hour | 0.2004 | 0.1483 | 0.9254 |
| Unique counterparties | 10.3 | 9 | 44 |
| Night transaction ratio | 0.1496 | 0.1119 | 0.6987 |
| KYC tier | 0.4295 | 0 | 2 |

[Return to the validation exercise](z-steps.md#5-implement-golden_validationpy)
