"""Record the 979-byte non-neural classifier without loading a neural network library."""

import ast
import base64
import csv
import hashlib
import json
from types import FunctionType

import numpy as np
from scipy.ndimage import affine_transform

from mnist.dataset import mnist
from mnist.demos.page import write_page
from mnist.paths import MODELS, RESULTS
from models.mnist980_hog import f


def pixels(values):
    return base64.b64encode(np.rint(values).clip(0, 255).astype(np.uint8).tobytes()).decode("ascii")


def observe(image):
    """Tap inputs and outputs of NumPy operations without modifying the source or global namespace."""
    record = {}

    def gradient(deskewed):
        record["deskew"] = deskewed
        record["gradient"] = np.gradient(deskewed)
        return record["gradient"]

    def sqrt(values):
        record["features"] = np.sqrt(values)
        return record["features"]

    def argmax(scores):
        record["scores"] = scores
        return np.argmax(scores)

    env = dict(f.__globals__, gradient=gradient, sqrt=sqrt, argmax=argmax)
    pred = FunctionType(f.__code__, env)(image)
    if pred != f(image):
        raise ValueError("Instrumented function changed the prediction")
    return pred, record


def example(i, image, label, head):
    pred, record = observe(image)
    axis = np.arange(28)[:, None] - 13.5
    slope = 0.75 * (axis * axis.T * image).sum() / (1 + (axis * axis * image).sum())

    # Intermediate shears help explain the transform. Only the last one is used for inference.
    frames = [
        affine_transform(image.astype(float), [[1, 0, 0], [s, 1, -13.5 * s]], order=1)
        for s in np.linspace(0, slope, 17)
    ]
    np.testing.assert_allclose(frames[-1], record["deskew"])
    gy, gx = record["gradient"]
    angles = np.arange(8)[:, None, None] * np.pi / 4
    response = ((gx + 1j * gy) * np.exp(1j * angles)).real.clip(0)
    pool = np.exp(-(((axis.T - np.arange(-9.5, 10, 3.8)[:, None]) / 2.7) ** 2))
    h = pool @ (response**3) @ pool.T
    features = record["features"]
    np.testing.assert_allclose(np.sqrt(h / (h.sum(0) + 1e-4)), features)

    # Published f(X) uses 0,1,2 directly. Accumulate in 48 groups of six columns.
    products = head * features.ravel()
    partials = products.reshape(10, 48, 6).sum(2).cumsum(1).T
    np.testing.assert_allclose(partials[-1], record["scores"])
    partials[-1] = record["scores"]
    # Select an interior pixel for the horizontal central difference in the replay.
    row, col = np.unravel_index(gx[:, 1:-1].argmax(), (28, 26))
    col += 1
    strip = record["deskew"][row, col - 1 : col + 2]
    np.testing.assert_allclose((strip[2] - strip[0]) / 2, gx[row, col])
    return {
        "id": i,
        "edge": {"row": int(row), "col": int(col), "pixels": strip.tolist()},
        "label": int(label),
        "pred": pred,
        "slope": slope,
        "shears": pixels(frames),
        "gx": pixels(127.5 + gx),
        "gy": pixels(127.5 + gy),
        "magnitude": pixels(255 * np.hypot(gx, gy) / np.hypot(gx, gy).max()),
        "angles": pixels(255 * response / response.max()),
        "features": features.reshape(8, 36).tolist(),
        "scores": np.vstack([np.zeros(10), partials]).tolist(),
    }


def collect():
    src = (MODELS / "mnist980_hog.py").read_bytes()
    report = json.loads((RESULTS / "test980.json").read_text())["models"]["mnist980_hog"]
    if hashlib.sha256(src).hexdigest() != report["sha256"]:
        raise ValueError("Run python -m mnist.verify before rendering")
    (literal,) = [
        n.value
        for n in ast.walk(ast.parse(src))
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    codes = np.array(list(map(ord, literal)))
    head = (codes // 3 ** np.arange(5)[:, None] % 3).reshape(10, 288)
    x, y = mnist("test")
    with (RESULTS / "predictions980.csv").open(newline="") as file:
        expected = list(csv.DictReader(file))
    indices = [int(np.flatnonzero(y == k)[0]) for k in range(10)] + [320, 321]
    examples = []
    for i in indices:
        sample = example(i, x[i], y[i], head)
        if (
            int(expected[i]["mnist980_hog"]) != sample["pred"]
            or int(expected[i]["label"]) != sample["label"]
        ):
            raise ValueError(f"Stale prediction at {i}")
        examples.append(sample)
    return {
        "model": {"bytes": codes.tolist(), "accuracy": report["accuracy"]},
        "examples": examples,
    }


def build():
    write_page("hog", collect())


if __name__ == "__main__":
    build()
