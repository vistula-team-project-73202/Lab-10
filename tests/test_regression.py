import json

import joblib
import numpy as np

# Your Lab 8 model accuracy. Stand-in value for now: UPDATE after you finish Lab 8.
LAB8_ACCURACY = 0.977
THRESHOLD = LAB8_ACCURACY - 0.02


def test_accuracy_on_fixed_1000_images():
    model = joblib.load("model/model.joblib")
    data = np.load("model/fixed_test_1000.npz")
    X, y = data["X"], data["y"]

    assert X.shape == (1000, 784)
    accuracy = (model.predict(X) == y).mean()
    print(f"accuracy={accuracy:.4f} threshold={THRESHOLD:.4f}")
    assert accuracy >= THRESHOLD