import numpy as np
import pytest

from app.preprocess import InputError, validate_and_prepare


def test_valid_image_is_flattened_float32():
    x = validate_and_prepare(np.zeros((28, 28)).tolist())
    assert x.shape == (1, 784)
    assert x.dtype == np.float32


def test_boundary_values_0_and_1_are_accepted():
    img = np.zeros((28, 28))
    img[0, 0] = 1.0
    validate_and_prepare(img.tolist())


def test_wrong_shape_rejected():
    with pytest.raises(InputError, match="shape"):
        validate_and_prepare([[1, 2], [3, 4]])


def test_value_above_one_rejected():
    img = np.full((28, 28), 0.5)
    img[3, 3] = 255
    with pytest.raises(InputError, match="\\[0, 1\\]"):
        validate_and_prepare(img.tolist())


def test_negative_value_rejected():
    img = np.full((28, 28), 0.5)
    img[0, 0] = -0.1
    with pytest.raises(InputError):
        validate_and_prepare(img.tolist())


def test_nan_rejected():
    img = np.zeros((28, 28))
    img[5, 5] = np.nan
    with pytest.raises(InputError, match="NaN"):
        validate_and_prepare(img.tolist())


def test_non_numeric_rejected():
    with pytest.raises(InputError):
        validate_and_prepare("not an image")