"""Send normal or brightness-shifted images to the running service."""
import sys

import numpy as np
import requests

mode = sys.argv[1]            # "normal" or "shifted"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300

X = np.load("model/fixed_test_1000.npz")["X"]
for i in range(n):
    x = X[i % len(X)]
    if mode == "shifted":
        x = np.clip(x + 0.3, 0.0, 1.0)   # simulated drift: brighter images
    r = requests.post("http://127.0.0.1:8000/predict",
                      json={"image": x.reshape(28, 28).tolist()})
    r.raise_for_status()
print(f"sent {n} {mode} requests")