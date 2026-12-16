"""Append one JSON line per request to logs/requests.jsonl."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_FILE = Path(__file__).resolve().parent.parent / "logs" / "requests.jsonl"


def log_request(x: np.ndarray, prediction: int, confidence: float, latency_ms: float) -> None:
    LOG_FILE.parent.mkdir(exist_ok=True)
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": hashlib.sha256(x.tobytes()).hexdigest()[:16],
        "prediction": prediction,
        "confidence": round(confidence, 6),
        "latency_ms": round(latency_ms, 3),
        # Mean pixel value: a cheap summary we can use for drift checks later
        "input_mean": round(float(x.mean()), 6),
    }
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(record) + "\n")