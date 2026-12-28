"""Bundle the Python models and a few labeled examples for offline use."""

import ast
import base64
import json

import numpy as np

from mnist.dataset import mnist
from mnist.experiments.tiny import BUDGETS
from mnist.paths import DEMOS, MODELS, RESULTS, WEB


def b64(data):
    return base64.b64encode(data).decode("ascii")


def payload():
    with np.load(MODELS / "packed.npz") as file:
        packed = dict(file)
    with np.load(MODELS / "fisher.npz") as file:
        for key in ("center", "axes", "mu", "var", "prob"):
            np.testing.assert_array_equal(file[key], packed[key])
        packed.update(w=file["w"], fullBias=file["bias"])
    codes = packed.pop("codes")
    model = {
        "floats": {k: b64(v.astype("<f4")) for k, v in packed.items()},
        "codes": b64(codes),
        "tiny": {},
    }
    for size in BUDGETS:
        tree = ast.parse((MODELS / f"mnist{size}.py").read_text())
        (seed,) = [
            v.value
            for v in ast.walk(tree)
            if isinstance(v, ast.Constant) and isinstance(v.value, bytes)
        ]
        model["tiny"][size] = b64(seed)
    return model


def build():
    x, y = mnist("test")
    pred = np.genfromtxt(RESULTS / "predictions.csv", names=True, delimiter=",", dtype=int)
    np.testing.assert_array_equal(y, pred["label"])
    ids = [int(np.flatnonzero(y == k)[0]) for k in range(10)]
    ids.extend(np.flatnonzero(y != pred["tiny154"])[:10].tolist())
    samples = [{"id": i, "label": int(y[i]), "data": b64(x[i])} for i in ids]
    stats = json.loads((RESULTS / "test.json").read_text())["models"]
    scores = {k: f"{v['accuracy']:.2%}" for k, v in stats.items()}
    text = (WEB / "index.html").read_text()
    for key, value in {
        "MODELS": json.dumps(payload()),
        "SAMPLES": json.dumps(samples),
        "SCORES": json.dumps(scores),
        "CLASSIFIER": (WEB / "model.js").read_text(),
        "APP": (WEB / "app.js").read_text(),
    }.items():
        text = text.replace("@@" + key + "@@", value)
    DEMOS.mkdir(exist_ok=True)
    (DEMOS / "handwriting.html").write_text(text)


if __name__ == "__main__":
    build()
