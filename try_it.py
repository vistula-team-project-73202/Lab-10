"""Send one real test image to the running service."""
import numpy as np
import requests

data = np.load("model/fixed_test_1000.npz")
image, label = data["X"][0].reshape(28, 28), int(data["y"][0])

r = requests.post("http://127.0.0.1:8000/predict", json={"image": image.tolist()})
print("status:", r.status_code)
print("true label:", label, "| response:", r.json()["prediction"], r.json()["confidence"])

bad = requests.post("http://127.0.0.1:8000/predict", json={"image": [[1, 2], [3, 4]]})
print("bad input ->", bad.status_code, bad.json())