"""Compare recent request inputs with the training reference (KS test + PSI)."""
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "logs" / "requests.jsonl"
ALERTS = ROOT / "logs" / "alerts.jsonl"
REF = ROOT / "model" / "reference_pixels.npy"

WINDOW = 300          # how many recent requests to compare
P_THRESHOLD = 0.01    # alert if KS p-value is below this
PSI_THRESHOLD = 0.2   # alert if PSI is above this


def psi(ref, cur, bins=10):
    edges = np.linspace(min(ref.min(), cur.min()), max(ref.max(), cur.max()), bins + 1)
    r = np.histogram(ref, edges)[0] / len(ref) + 1e-6
    c = np.histogram(cur, edges)[0] / len(cur) + 1e-6
    return float(np.sum((c - r) * np.log(c / r)))


def main():
    # Feature: mean pixel value of each image (brightness)
    ref = np.load(REF).mean(axis=1)

    rows = [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]
    cur = np.array([r["input_mean"] for r in rows][-WINDOW:])
    if len(cur) < 50:
        print(f"Only {len(cur)} requests logged, need at least 50.")
        return

    ks = ks_2samp(ref, cur)
    score = psi(ref, cur)
    alert = bool(ks.pvalue < P_THRESHOLD or score > PSI_THRESHOLD)

    print(f"requests compared: {len(cur)}")
    print(f"KS statistic={ks.statistic:.4f}  p-value={ks.pvalue:.3g}  (alert if p < {P_THRESHOLD})")
    print(f"PSI={score:.4f}  (alert if > {PSI_THRESHOLD})")
    print("DRIFT ALERT" if alert else "No drift detected")

    if alert:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "alert": "input_drift",
            "ks_p_value": float(ks.pvalue),
            "psi": score,
            "n": len(cur),
        }
        with open(ALERTS, "a") as f:
            f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()