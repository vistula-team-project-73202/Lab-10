"""Input validation and preprocessing. Contract: 28x28 float32 values in [0, 1]."""
import numpy as np


class InputError(ValueError):
    """Raised when the request image does not match the input schema."""


def validate_and_prepare(image) -> np.ndarray:
    """Return a (1, 784) float32 array, or raise InputError with a clear message."""
    try:
        arr = np.asarray(image, dtype=np.float32)
    except (ValueError, TypeError):
        raise InputError("'image' must be a 28x28 nested list of numbers")

    if arr.shape != (28, 28):
        raise InputError(f"'image' must have shape (28, 28), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise InputError("'image' contains NaN or infinite values")
    if arr.min() < 0.0 or arr.max() > 1.0:
        raise InputError(
            f"pixel values must be in [0, 1], got range [{arr.min():.3f}, {arr.max():.3f}]"
        )
    return arr.reshape(1, 784)