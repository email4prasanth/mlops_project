# Transaction risk scorer — interview notes

**Live model: `txn-risk-scorer` version `1.0.0`.** I verified the version through [the local Docker service](http://127.0.0.1:8080/v1/model). I retained the baseline because it had the highest ROC AUC on the 2,000 labeled cases in [eval.csv](data/eval.csv).

## Release decisions

[The gate](gate.py) scores each account using the probability of class 1. The [release policy](release_policy.json) requires ROC AUC of at least 0.85 and permits a drop of at most 0.02 from the live version.

| Version | ROC AUC | Drop vs. baseline | Decision |
| --- | ---: | ---: | --- |
| 1.0.0 | 0.911713 | — | **Retained.** Best measured score. |
| 1.1.0 | 0.909843 | 0.001871 | **PROMOTE.** Passed both limits. Used for the rollback drill. |
| 1.2.0 | 0.700235 | 0.211478 | **BLOCK.** Failed both limits. Deployment exited with code 1. |

The gate calculates drops before rounding the displayed scores.

## Serving and recovery

The [FastAPI service](service/app.py) verifies the mounted ONNX file's SHA-256 at startup and reuses one session per worker. The [Docker validation report](docker_validation_report.json) recorded **10 passes, zero failures and zero warnings**. All 127 golden cases matched. With 100 requests and eight concurrent clients, P95 was **20.2 ms** against a 300 ms target, with zero request errors.

I simulated a failure after `1.1.0` passed validation. [The deployment script](deploy.py) restored the original container `6b76112a9e59`. All 10 checks passed again on `1.0.0`. Exit code 1 signaled the failed release. The second validation confirmed recovery.

## Monitoring and next priorities

Prometheus reported both scrape targets **UP**. The API exports request counts, latency and predictions by label. Promtool validated [both alert rules](observability/alerts.yml). After reload, Prometheus evaluated `ServiceDown` and `AbnormalPredictionDistribution` with health `ok`. Both were inactive.

With another day, I would prioritize these three changes in order.

1. **Test alert firing and recovery.** Simulate a one-minute scrape outage and a two-minute period when one label exceeds 95% of at least 100 predictions over five minutes.
2. **Preserve monitoring across deployments.** Attach replacement containers to `mlops-network` and verify Prometheus can scrape the service after promotion and rollback.
3. **Reduce deployment downtime.** Validate a candidate on a separate port before switching traffic. Keep the previous container ready for rollback.
