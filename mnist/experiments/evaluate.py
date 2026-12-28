"""Score the five original artifacts. Use python -m mnist.verify for the 980-byte experiments."""

import csv
import hashlib
import json
import runpy

import numpy as np

from mnist.dataset import mnist
from mnist.experiments.compress import decode
from mnist.experiments.fisher import paired
from mnist.experiments.tiny import BUDGETS
from mnist.paths import MODELS, RESULTS


def load_model(name):
    with np.load(MODELS / f"{name}.npz", allow_pickle=False) as file:
        book = dict(file)
    bias = book.pop("bias")
    if "codes" in book:
        w = decode(book.pop("codes"), book.pop("scale"))
    else:
        w = book.pop("w")
    return book, w, bias


def evaluate():
    x, y = mnist("test")
    predictions = {}
    stats = {}

    def record(name, path, pred):
        predictions[name] = pred
        matrix = np.bincount(y.astype(int) * 10 + pred, minlength=100).reshape(10, 10)
        right = int(np.trace(matrix))
        stats[name] = {
            "correct": right,
            "accuracy": right / len(y),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "confusion": matrix.tolist(),
        }
        print(f"{name:10} {right}/{len(y)}  {right / len(y):.2%}  {path.stat().st_size:,} bytes")

    for size, budget in BUDGETS.items():
        path = MODELS / f"mnist{size}.py"
        assert path.stat().st_size == budget
        f = runpy.run_path(str(path))["f"]
        record(f"tiny{size}", path, np.array([f(img) for img in x]))
    for name in ("fisher", "packed"):
        book, w, bias = load_model(name)
        pred = (paired(x, book) @ w + bias).argmax(1)
        record(name, MODELS / f"{name}.npz", pred)
    result = {"split": "MNIST test", "count": len(y), "models": stats}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "test.json").write_text(json.dumps(result, indent=2) + "\n")
    with (RESULTS / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "label", *predictions])
        writer.writerows(zip(range(len(y)), y, *predictions.values()))


if __name__ == "__main__":
    evaluate()
