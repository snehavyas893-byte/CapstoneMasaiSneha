"""Part E: run the API checks, release gates and a 200-request load, and write the verification log."""
import json
import os
import re
import subprocess
import sys
import tempfile

os.environ.setdefault("PARTD_BACKEND", "stub")

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from mlops.monitoring import LOG_PATH, METRICS
from src.report import table, write_section

np.random.seed(42)
ENV = {**os.environ, "PYTHONPATH": "."}
LOG, REPORT = "docs/verification_log.md", "reports/partE_serving_and_responsible_ai.md"
LOG_ORDER = ["api_checks", "docker", "gates", "monitoring"]
REPORT_ORDER = ["api", "packaging", "gates", "logging", "drift", "fairness", "privacy", "documentation",
                "oversight", "git"]
REPORT_TITLE = "# Part E: Serving, MLOps and responsible AI"


def run(command):
    done = subprocess.run(command, env=ENV, capture_output=True, text=True)
    return done.returncode, (done.stdout + done.stderr).strip()


def block(command, code, output):
    return ["```", "$ " + command, output, f"(exit status {code})", "```", ""]


def log_section(key, lines):
    write_section(LOG, key, lines, order=LOG_ORDER, title="# Verification log")


def report_section(key, lines):
    write_section(REPORT, key, lines, order=REPORT_ORDER, title=REPORT_TITLE)


# ---- 1. API checks ----
code, out = run([sys.executable, "tests/api_checks.py"])
assert code == 0, out
log_section("api_checks", ["## API checks", ""] + block("PYTHONPATH=. python tests/api_checks.py", code, out))
print("api checks: exit", code)

# ---- 3. release gates: one passing, one failing run ----
code_ok, out_ok = run([sys.executable, "mlops/pipeline_gates.py"])
broken = pd.read_csv("data/train.csv")
broken["distance_km"] = 3.0                      # one feature column is constant
with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as handle:
    broken.to_csv(handle.name, index=False)
code_bad, out_bad = run([sys.executable, "mlops/pipeline_gates.py", "--train", handle.name])
assert code_ok == 0 and code_bad != 0
reason = ("The minority-share threshold is configurable because cancellation is naturally rare, so a fixed "
          "high value would block a healthy dataset; it is relaxed to 5% while still catching a collapse of "
          "the rare class.")
log_section("gates", ["## Release gates", "", "Passing run:", ""]
            + block("PYTHONPATH=. python mlops/pipeline_gates.py", code_ok, out_ok)
            + ["Deliberately failing run (one feature column made constant):", ""]
            + block("PYTHONPATH=. python mlops/pipeline_gates.py --train <copy with constant distance_km>",
                    code_bad, out_bad) + [reason, ""])
report_section("gates", ["## 3. Release gates", "",
                         "`mlops/pipeline_gates.py` has a data gate, a model gate and an output gate. Each returns "
                         "pass or fail with reasons, and the script exits non-zero on failure. The passing and "
                         "failing runs are pasted in docs/verification_log.md.", "", reason, ""])
print("gates: pass exit", code_ok, "| fail exit", code_bad)

# ---- 4. logging and metrics: 200 simulated requests ----
FIELDS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km", "prep_time_min",
          "rider_load", "weather", "payment_mode", "promo_used"]
rows = pd.read_csv("data/test.csv").dropna(subset=FIELDS).head(100)
LOG_PATH.parent.mkdir(exist_ok=True)
LOG_PATH.write_text("")
METRICS.reset()
with TestClient(app) as client:
    METRICS.reset()
    for _, row in rows.iterrows():
        payload = json.loads(row[FIELDS].to_json())
        assert client.post("/predict/eta", json=payload).status_code == 200
        assert client.post("/predict/cancel-risk", json=payload).status_code == 200
    snapshot = METRICS.snapshot()
lines = LOG_PATH.read_text().splitlines()
assert len(lines) == 200
sample = [lines[i] for i in np.linspace(0, 199, 20).astype(int)]
assert all(set(json.loads(l)) == {"timestamp", "model_version", "endpoint", "prediction", "confidence",
                                  "latency_ms"} for l in lines)          # no request body, no personal data
latency = snapshot["latency_ms"]
print(f"latency ms: P50 {latency['p50']:.2f} P95 {latency['p95']:.2f} P99 {latency['p99']:.2f}")
why = ("The P99 matters more than the average because a few very slow requests are hidden by the mean, "
       "yet those are the orders where a customer waits or a timeout fires.")
log_section("monitoring", ["## Latency and log lines", "", "200 simulated requests (100 ETA, 100 cancel-risk) "
                           "through the test client.", ""]
            + table(["P50 (ms)", "P95 (ms)", "P99 (ms)"], [(f"{latency['p50']:.2f}", f"{latency['p95']:.2f}",
                                                           f"{latency['p99']:.2f}")])
            + [f"Counters and gauge: total predictions {snapshot['total_predictions']}, total errors "
               f"{snapshot['total_errors']}, share of the last 100 cancel-risk predictions flagged "
               f"{snapshot['flagged_share_last_100']:.2f}.", "", why, "", "20 sample log lines "
               "(logs/predictions.jsonl is not committed):", "", "```"] + sample + ["```", ""])
report_section("logging", ["## 4. Logging and metrics", "",
                           "Every prediction writes one JSON line with timestamp, model version, endpoint, "
                           "prediction, confidence and latency, and never the request body or personal data. "
                           "`mlops/monitoring.py` keeps a counter (total predictions and errors), a gauge (share "
                           "of the last 100 cancel-risk predictions flagged) and a latency distribution.", ""]
               + table(["requests", "P50 (ms)", "P95 (ms)", "P99 (ms)"],
                       [(200, f"{latency['p50']:.2f}", f"{latency['p95']:.2f}", f"{latency['p99']:.2f}")])
               + [why, ""])

# ---- API and packaging report sections ----
report_section("api", ["## 1. API", "",
                       "`app/main.py` serves GET /, GET /health, GET /info, POST /predict/eta, POST "
                       "/predict/cancel-risk and POST /support/ask. Request bodies are validated with Pydantic "
                       "(items at least 1, weather limited to clear, rain and heavy_rain, and so on). Models load "
                       "once at start-up. Both saved pipelines begin with `build_features` through a "
                       "FunctionTransformer that carries the training frequency counts, so training and serving "
                       "use one code path. `tests/api_checks.py` checks 200 responses, the 422 case, equality of "
                       "API and offline predictions within 1e-9 on five test rows, and a refused injection. "
                       "Output is in docs/verification_log.md.", ""])
dockerfile = open("Dockerfile").read()
pins = [l for l in open("requirements.txt").read().splitlines() if l and not l.startswith("-")]
assert all("==" in l for l in pins) and "python:3.12-slim" in dockerfile
assert dockerfile.index("COPY requirements.txt") < dockerfile.index("COPY . .")
report_section("packaging", ["## 2. Packaging", "",
                             f"`requirements.txt` pins {len(pins)} packages with exact versions. `.gitignore` excludes "
                             "__pycache__, virtual environments, chroma_store and logs. `.dockerignore` keeps large "
                             "data files out of the image. The Dockerfile starts from python:3.12-slim, sets /app as "
                             "the working directory, installs requirements before copying the code, and starts "
                             "Uvicorn on 0.0.0.0:8000. The CPU build of PyTorch comes from the extra index line at "
                             "the top of requirements.txt. Inside the container /support/ask returns the refusal "
                             "string because the Chroma store is not copied in.", ""])

# ---- 7. git history ----
done = subprocess.run(["git", "log", "--pretty=%ad|%s", "--date=format:%Y-%m-%d"], capture_output=True, text=True)
if done.returncode == 0 and done.stdout.strip():
    commits = [l.split("|", 1) for l in done.stdout.strip().splitlines()]
    inside = [(d, m) for d, m in commits if "2026-12-01" <= d <= "2026-12-20"]
    days = sorted({d for d, _ in inside})
    short = [m for _, m in inside if len(m.split()) < 5]
    summary = (f"{len(inside)} commits on {len(days)} different days between 1 and 20 December 2026 "
               f"({', '.join(days)}). Commit messages shorter than five words: {len(short)}.")
else:
    summary = "No git history was found where this script ran."
print(summary)
report_section("git", ["## 7. Version control and README", "", summary, "",
                       "Code lives in modules under src/, app/, guardrails/ and mlops/, with one runnable script per "
                       "step in scripts/. The README lists the reproduction commands in order, the free-path "
                       "choices and how to run the API.", ""])
print("verification log and report sections written")
