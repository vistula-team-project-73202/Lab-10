"""Load test for the /predict endpoint."""
import numpy as np
from locust import HttpUser, between, task

# Load 100 real test images once, then reuse them in every request
_data = np.load("model/fixed_test_1000.npz")
IMAGES = [x.reshape(28, 28).tolist() for x in _data["X"][:100]]


class PredictUser(HttpUser):
    wait_time = between(0.0, 0.0)  # no pause: hit the server as fast as possible

    def on_start(self):
        self.i = 0

    @task
    def predict(self):
        img = IMAGES[self.i % len(IMAGES)]
        self.i += 1
        self.client.post("/predict", json={"image": img})