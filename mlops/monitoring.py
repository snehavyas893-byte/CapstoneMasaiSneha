"""Prediction metrics (counter, gauge, latency distribution) and structured JSON logging."""
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_PATH = Path(__file__).resolve().parents[1] / "logs" / "predictions.jsonl"


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.total_predictions = 0                    # counter
        self.total_errors = 0                         # counter
        self.recent_flags = deque(maxlen=100)         # source of the gauge
        self.latencies_ms = []                        # latency distribution

    def record(self, latency_ms, flagged=None):
        with self.lock:
            self.total_predictions += 1
            self.latencies_ms.append(latency_ms)
            if flagged is not None:
                self.recent_flags.append(int(flagged))

    def error(self):
        with self.lock:
            self.total_errors += 1

    def flagged_share(self):
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        return float(np.mean(self.recent_flags)) if self.recent_flags else 0.0

    def percentiles(self):
        if not self.latencies_ms:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        p50, p95, p99 = np.percentile(self.latencies_ms, [50, 95, 99])
        return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share(), "latency_ms": self.percentiles()}


METRICS = Metrics()


def log_prediction(endpoint, model_version, prediction, confidence, latency_ms):
    """One JSON line per request. The request body, personal data and keys are never written."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(), "model_version": model_version,
            "endpoint": endpoint, "prediction": prediction, "confidence": confidence,
            "latency_ms": round(latency_ms, 3)}
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(line) + "\n")
