"""Train a small stand-in model on MNIST and save everything the service needs."""
import json
import urllib.request
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# Paths are relative to this file, so it works wherever you run it from
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
MNIST_FILE = MODEL_DIR / "mnist.npz"

# 1. Download MNIST once (about 11 MB), then reuse the local copy
if not MNIST_FILE.exists():
    print("Downloading MNIST...")
    urllib.request.urlretrieve(MNIST_URL, MNIST_FILE)

data = np.load(MNIST_FILE)
X = np.concatenate([data["x_train"], data["x_test"]])
y = np.concatenate([data["y_train"], data["y_test"]])

# Flatten 28x28 images to 784 values, normalize to float32 in [0, 1]
X = (X.reshape(-1, 784) / 255.0).astype(np.float32)
y = y.astype(np.int64)
print(f"Loaded {X.shape[0]} images, pixel range {X.min()} to {X.max()}")

# 2. Fixed split so results are reproducible
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10000, random_state=42, stratify=y
)

# 3. Train a small neural network
print("Training...")
model = MLPClassifier(hidden_layer_sizes=(128,), max_iter=20, random_state=42)
model.fit(X_train, y_train)

# 4. Accuracy on the full test set
acc = model.score(X_test, y_test)
print(f"Test accuracy: {acc:.4f}")

# 5. Save the model
joblib.dump(model, MODEL_DIR / "model.joblib")

# 6. Save a FIXED set of 1000 test images for the regression test (task 3)
X_fixed, y_fixed = X_test[:1000], y_test[:1000]
np.savez(MODEL_DIR / "fixed_test_1000.npz", X=X_fixed, y=y_fixed)
fixed_acc = model.score(X_fixed, y_fixed)

# 7. Save a reference sample of training pixels for drift detection (task 6)
rng = np.random.default_rng(0)
idx = rng.choice(len(X_train), size=5000, replace=False)
np.save(MODEL_DIR / "reference_pixels.npy", X_train[idx])

# 8. Record the numbers the tests will need
with open(MODEL_DIR / "metadata.json", "w") as f:
    json.dump({"test_accuracy": acc, "fixed_1000_accuracy": fixed_acc}, f, indent=2)
print(f"Fixed-1000 accuracy: {fixed_acc:.4f}")
print("Saved model files to:", MODEL_DIR)