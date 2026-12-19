# Verification log

<!-- section:api_checks -->
## API checks

```
$ PYTHONPATH=. python tests/api_checks.py
both pipelines start with build_features
all endpoints return 200 for valid input
invalid body (items = 0) returns 422
row 0: API eta 49.691276 = offline 49.691276; API risk 0.019199 = offline 0.019199
row 1: API eta 57.023577 = offline 57.023577; API risk 0.194349 = offline 0.194349
row 2: API eta 58.950468 = offline 58.950468; API risk 0.011840 = offline 0.011840
row 3: API eta 35.195543 = offline 35.195543; API risk 0.007216 = offline 0.007216
row 4: API eta 58.429354 = offline 58.429354; API risk 0.534027 = offline 0.534027
injection attempt to /support/ask is refused
ALL CHECKS PASSED
(exit status 0)
```

<!-- end -->
<!-- section:docker -->
## Docker

```
$ docker build -t zomato-api .
#10 [5/5] COPY . .
#10 DONE 1.0s

#11 exporting to image
#11 exporting layers
#11 exporting layers 73.4s done
#11 exporting manifest sha256:a87b0b09be8db780a7c8d027c39f04ac02b36e38378b5c6ea7cc104e61763287 0.0s done
#11 exporting config sha256:eae93585471e7a5dd43a52cb32e672a8ba4912e5ca6651b13ed004d7e744f3b4 0.0s done
#11 exporting attestation manifest sha256:ffa9ac5b97827fd5f6ddb1c9000344fd6a59567b4b9d23913f115a9012378bf7
#11 exporting attestation manifest sha256:ffa9ac5b97827fd5f6ddb1c9000344fd6a59567b4b9d23913f115a9012378bf7 0.0s done
#11 exporting manifest list sha256:3eff0ad31816c737d09ff5d98a63eff19f05497ee909b423889c8538006828bd 0.0s done
#11 naming to docker.io/library/zomato-api:latest 0.1s done
#11 unpacking to docker.io/library/zomato-api:latest
#11 unpacking to docker.io/library/zomato-api:latest 71.0s done
#11 DONE 144.9s
(exit status 0)
```

```
$ docker run -d --name zomato-api-run -p 8000:8000 zomato-api
28f4ddcaf4614e072d6d88d70370caef8463227fa8639bd502dcde29978b80c4
(exit status 0)
```

```
$ curl http://localhost:8000/health
{"status":"ok"}
```

Inside the container /support/ask returns the refusal string with refused true, because the Chroma store is not part of the image.

<!-- end -->
<!-- section:gates -->
## Release gates

Passing run:

```
$ PYTHONPATH=. python mlops/pipeline_gates.py
data gate: PASS
  - 9568 rows, 20 features, minority share 0.065
model gate: PASS
  - ETA RMSE 4.92 vs baseline 14.75; cancel PR AUC 0.332 (positive rate 0.066)
output gate: PASS
  - labels are 0/1 and all ETA predictions are positive
RESULT: all gates passed
(exit status 0)
```

Deliberately failing run (one feature column made constant):

```
$ PYTHONPATH=. python mlops/pipeline_gates.py --train <copy with constant distance_km>
data gate: FAIL
  - constant feature(s): distance_km, distance_band
model gate: PASS
  - ETA RMSE 4.92 vs baseline 14.75; cancel PR AUC 0.332 (positive rate 0.066)
output gate: PASS
  - labels are 0/1 and all ETA predictions are positive
RESULT: release blocked by data gate
(exit status 1)
```

The minority-share threshold is configurable because cancellation is naturally rare, so a fixed high value would block a healthy dataset; it is relaxed to 5% while still catching a collapse of the rare class.

<!-- end -->
<!-- section:monitoring -->
## Latency and log lines

200 simulated requests (100 ETA, 100 cancel-risk) through the test client.

| P50 (ms) | P95 (ms) | P99 (ms) |
|---|---|---|
| 11.49 | 21.38 | 35.61 |

Counters and gauge: total predictions 200, total errors 0, share of the last 100 cancel-risk predictions flagged 0.27.

The P99 matters more than the average because a few very slow requests are hidden by the mean, yet those are the orders where a customer waits or a timeout fires.

20 sample log lines (logs/predictions.jsonl is not committed):

```
{"timestamp": "2026-12-19T04:50:46.930689+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 49.69, "confidence": 0.95, "latency_ms": 35.581}
{"timestamp": "2026-12-19T04:50:47.090542+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 35.9, "confidence": 0.95, "latency_ms": 12.266}
{"timestamp": "2026-12-19T04:50:47.237882+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 58.93, "confidence": 0.95, "latency_ms": 11.045}
{"timestamp": "2026-12-19T04:50:47.401568+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9162, "latency_ms": 11.459}
{"timestamp": "2026-12-19T04:50:47.548001+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9845, "latency_ms": 11.058}
{"timestamp": "2026-12-19T04:50:47.768399+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 53.2, "confidence": 0.95, "latency_ms": 17.763}
{"timestamp": "2026-12-19T04:50:47.970705+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 37.44, "confidence": 0.95, "latency_ms": 11.452}
{"timestamp": "2026-12-19T04:50:48.130377+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9484, "latency_ms": 11.078}
{"timestamp": "2026-12-19T04:50:48.276505+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 1}, "confidence": 0.8823, "latency_ms": 11.266}
{"timestamp": "2026-12-19T04:50:48.479260+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 90.69, "confidence": 0.95, "latency_ms": 21.97}
{"timestamp": "2026-12-19T04:50:48.629678+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 36.46, "confidence": 0.95, "latency_ms": 11.764}
{"timestamp": "2026-12-19T04:50:48.882902+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 1}, "confidence": 0.6976, "latency_ms": 11.339}
{"timestamp": "2026-12-19T04:50:49.058571+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9524, "latency_ms": 11.427}
{"timestamp": "2026-12-19T04:50:49.214500+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 55.74, "confidence": 0.95, "latency_ms": 10.978}
{"timestamp": "2026-12-19T04:50:49.354284+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 49.47, "confidence": 0.95, "latency_ms": 11.48}
{"timestamp": "2026-12-19T04:50:49.542831+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9855, "latency_ms": 11.719}
{"timestamp": "2026-12-19T04:50:49.688587+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9582, "latency_ms": 10.962}
{"timestamp": "2026-12-19T04:50:49.843110+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 38.97, "confidence": 0.95, "latency_ms": 11.079}
{"timestamp": "2026-12-19T04:50:50.021240+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 74.78, "confidence": 0.95, "latency_ms": 11.063}
{"timestamp": "2026-12-19T04:50:50.174421+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9577, "latency_ms": 11.04}
```

<!-- end -->
