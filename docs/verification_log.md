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
#10 DONE 0.9s

#11 exporting to image
#11 exporting layers
#11 exporting layers 57.7s done
#11 exporting manifest sha256:2fb93d8d538b1867c7017935575f00c16f681ac15510761868f8eb668b459807 0.0s done
#11 exporting config sha256:a99465a6324f88b0a34a287af963cfad62b711e583c5bc05e914da34c3f01acf 0.0s done
#11 exporting attestation manifest sha256:a2cf817964ceae181075bf5e3ebd6c4cd536ee182675fc20f6362ed011821b5b
#11 exporting attestation manifest sha256:a2cf817964ceae181075bf5e3ebd6c4cd536ee182675fc20f6362ed011821b5b 0.0s done
#11 exporting manifest list sha256:1425c95659b733f792b052a9cabbe4127bd68bbbe553515d723666a8988b2c56 0.0s done
#11 naming to docker.io/library/zomato-api:latest 0.0s done
#11 unpacking to docker.io/library/zomato-api:latest
#11 unpacking to docker.io/library/zomato-api:latest 75.0s done
#11 DONE 132.9s
(exit status 0)
```

```
$ docker run -d --name zomato-api-run -p 8000:8000 zomato-api
d29d4562969a2341cbff5f7180e4a24d70e4d7195f780d708c7fbc20df369dcc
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
| 11.58 | 19.82 | 23.44 |

Counters and gauge: total predictions 200, total errors 0, share of the last 100 cancel-risk predictions flagged 0.27.

The P99 matters more than the average because a few very slow requests are hidden by the mean, yet those are the orders where a customer waits or a timeout fires.

20 sample log lines (logs/predictions.jsonl is not committed):

```
{"timestamp": "2026-12-19T05:31:45.156188+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 49.69, "confidence": 0.95, "latency_ms": 36.836}
{"timestamp": "2026-12-19T05:31:45.327499+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 35.9, "confidence": 0.95, "latency_ms": 22.469}
{"timestamp": "2026-12-19T05:31:45.568516+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 58.93, "confidence": 0.95, "latency_ms": 11.744}
{"timestamp": "2026-12-19T05:31:45.756665+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9162, "latency_ms": 11.908}
{"timestamp": "2026-12-19T05:31:45.903634+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9845, "latency_ms": 10.932}
{"timestamp": "2026-12-19T05:31:46.066654+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 53.2, "confidence": 0.95, "latency_ms": 11.52}
{"timestamp": "2026-12-19T05:31:46.216697+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 37.44, "confidence": 0.95, "latency_ms": 11.718}
{"timestamp": "2026-12-19T05:31:46.400417+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9484, "latency_ms": 11.312}
{"timestamp": "2026-12-19T05:31:46.543673+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 1}, "confidence": 0.8823, "latency_ms": 11.522}
{"timestamp": "2026-12-19T05:31:46.723339+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 90.69, "confidence": 0.95, "latency_ms": 11.771}
{"timestamp": "2026-12-19T05:31:46.869653+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 36.46, "confidence": 0.95, "latency_ms": 11.259}
{"timestamp": "2026-12-19T05:31:47.063646+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 1}, "confidence": 0.6976, "latency_ms": 11.48}
{"timestamp": "2026-12-19T05:31:47.229590+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9524, "latency_ms": 14.283}
{"timestamp": "2026-12-19T05:31:47.428262+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 55.74, "confidence": 0.95, "latency_ms": 12.073}
{"timestamp": "2026-12-19T05:31:47.571097+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 49.47, "confidence": 0.95, "latency_ms": 11.282}
{"timestamp": "2026-12-19T05:31:47.739610+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9855, "latency_ms": 11.01}
{"timestamp": "2026-12-19T05:31:47.882301+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9582, "latency_ms": 11.132}
{"timestamp": "2026-12-19T05:31:48.065625+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 38.97, "confidence": 0.95, "latency_ms": 12.196}
{"timestamp": "2026-12-19T05:31:48.212414+00:00", "model_version": "eta-0395699e", "endpoint": "/predict/eta", "prediction": 74.78, "confidence": 0.95, "latency_ms": 10.828}
{"timestamp": "2026-12-19T05:31:48.418638+00:00", "model_version": "cancel-68fa1c4c", "endpoint": "/predict/cancel-risk", "prediction": {"flag": 0}, "confidence": 0.9577, "latency_ms": 18.532}
```

<!-- end -->
