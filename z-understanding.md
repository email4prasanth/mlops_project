Model Card Understanding: txn-risk-scorer v1.0.0
1. Model Name and Version
Model name: txn-risk-scorer

Model version: 1.0.0

Summary: Scores the risk that a bank account is being used to pass funds through quickly. Trained on synthetic data for an interview exercise. Not a production model and not related to any RBIH system.

Release notes: Baseline release.

Artifact: model.onnx (ONNX format, opset 17 / ai.onnx.ml 3, 33,111 bytes)

2. SHA-256 Checksum
text
0960c52f8105da3477b915008a1769f44c5f07079ae24e2c015a62fe8437b922
This is the expected integrity hash of model.onnx — useful for verifying the artifact was not altered.

3. Input Tensor
Tensor name: features

Data type: float32

Shape: ["batch", 8] — one row per instance, 8 features per row.

4. Feature Order (exact, index 0 → 7)
Index	Feature name	API type	Min	Max	Unit	Description
0	account_age_days	int	0	20000	days	Days since account opened
1	txn_count_24h	int	0	10000	count	Transactions in last 24h
2	inbound_amount_24h	float	0.0	1,000,000,000.0	INR	Total credits in last 24h
3	outbound_amount_24h	float	0.0	1,000,000,000.0	INR	Total debits in last 24h
4	pct_outbound_within_1h	float	0.0	1.0	ratio	Share of inbound funds moved out within 1h
5	unique_counterparties_7d	int	0	10000	count	Distinct counterparties in last 7 days
6	night_txn_ratio	float	0.0	1.0	ratio	Share of txns between 00:00–05:00 IST
7	kyc_tier	int	0	2	enum	0 = full KYC, 1 = partial, 2 = minimal
Critical: Any serving code must assemble the 8-element float32 vector in this exact order before calling the model. Note the API types (int vs float) — the tensor itself is all float32, but the source fields have declared API types.

5. Output Labels
Tensor name: label

Dtype: int64

Shape: ["batch"]

Meaning: 1 = high risk, 0 = low risk — defined as the argmax of probabilities.

Decision threshold: 0.5 (per decision_threshold field). Note: the label is argmax-based, so with a 2-class model, label 1 corresponds to probabilities[:, 1] > 0.5.

6. Output Probabilities
Tensor name: probabilities

Dtype: float32

Shape: ["batch", 2]

Meaning: Column 1 (probabilities[:, 1]) is the risk score in [0, 1]. Column 0 is the low-risk probability.

The release policy confirms scoring uses probabilities[:, 1] with features in model_card feature_order.

7. Supporting Context (relevant to understanding the model)
Validation metrics (held-out split, 5,000 rows; training data 20,000 rows, positive rate 0.1379):

ROC AUC: 0.9019

Precision @ 0.5: 0.7754

Recall @ 0.5: 0.7504

Release policy gates (from release_policy.json):

min_roc_auc: 0.85 → v1.0.0's 0.9019 passes.

max_roc_auc_drop_vs_current: 0.02 → relevant for promotion comparisons.

Eval dataset: data/eval.csv, label column is_high_risk, score = probabilities[:, 1].

Golden examples (golden.jsonl) confirm the scoring convention: e.g., first instance has risk_score: 0.038483 and label: 0; second has 0.026812 and label: 0 — both low-risk, consistent with probabilities[:, 1] being the risk score and threshold 0.5.

Sample request (data/sample_request.json) shows two instances in instances array: a benign long-tenured account (expected low risk) and a very new, high-velocity, high-throughput, minimal-KYC account (expected high risk) — useful for smoke-testing the serving path.

8. Reference Stats (for drift/validation awareness)
Notable reference distributions: account_age_days mean 709.4 (p50 448, p99 4421); txn_count_24h mean 6.7 (p99 29); inbound_amount_24h mean 47,554 (p99 618,493); pct_outbound_within_1h mean 0.2004 (p99 0.9254); unique_counterparties_7d mean 10.3 (p99 44); night_txn_ratio mean 0.1496 (p99 0.6987); kyc_tier mean 0.4295 (p50 0, p99 2). These can be used to sanity-check incoming feature distributions against training.

9. Build/Runtime Provenance
scikit-learn 1.9.1, skl2onnx 1.20.0, onnx 1.23.2, onnxruntime tested 1.32.0, Python 3.13.18. Algorithm: GradientBoostingClassifier (n_estimators=60, max_depth=3, learning_rate=0.1).

Bottom line for implementation: Load model.onnx, verify SHA-256, feed a float32 tensor named features of shape [batch, 8] with columns strictly ordered [account_age_days, txn_count_24h, inbound_amount_24h, outbound_amount_24h, pct_outbound_within_1h, unique_counterparties_7d, night_txn_ratio, kyc_tier] and values clamped/validated against the declared min/max; read probabilities[:, 1] as the risk score and label as the 0/1 argmax classification (threshold 0.5).

Input
Pos	Feature	API type	Valid range
0	account_age_days	int	0 – 20000
1	txn_count_24h	int	0 – 10000
2	inbound_amount_24h	float	0.0 – 1,000,000,000.0 (INR)
3	outbound_amount_24h	float	0.0 – 1,000,000,000.0 (INR)
4	pct_outbound_within_1h	float	0.0 – 1.0 (ratio)
5	unique_counterparties_7d	int	0 – 10000
6	night_txn_ratio	float	0.0 – 1.0 (ratio)
7	kyc_tier	int	0, 1, or 2 (0=full, 1=partial, 2=minimal KYC)

output

Tensor	Dtype	Shape	Meaning
label	int64	[batch]	1 = high risk, 0 = low risk (argmax of probabilities)
probabilities	float32	[batch, 2]	Column 0 = low-risk prob, Column 1 = risk score in [0, 1]

Input row
[320, 7, 25360.88, 7967.25, 0.052, 5, 0.098, 1]
Output:
label = 0
probabilities = [~0.9615, 0.038483]   → risk_score = 0.038483