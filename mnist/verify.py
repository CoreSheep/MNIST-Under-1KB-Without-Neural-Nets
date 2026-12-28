"""Measure standalone MNIST programs on the full test split in separate fresh directories."""

import argparse
import ast
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mnist.dataset import mnist
from mnist.paths import MODELS, RESULTS

LIMIT = 980
TARGET = 9990
PROGRAMS = ("mnist980", "mnist980_hog")
RUNNER = """
import runpy
import sys
import numpy as np

f = runpy.run_path("classifier.py")["f"]
if "torch" in sys.modules:
    sys.modules["torch"].set_num_threads(1)

predictions = bytearray()
for image in np.frombuffer(sys.stdin.buffer.read(), np.uint8).reshape(-1,28,28):
    digit = f(image.copy())
    if type(digit) is not int or not 0 <= digit < 10:
        raise ValueError(f"Invalid digit {digit!r}")
    predictions.append(digit)
sys.stdout.buffer.write(predictions)
"""


def isolated(program, images):
    if len(program) > LIMIT:
        raise ValueError(f"Oversize submission, {len(program)} bytes")
    if images.shape[1:] != (28, 28) or images.dtype != np.uint8:
        raise ValueError("Expected uint8 pixels in 28x28 images")
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "classifier.py").write_bytes(program)
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", RUNNER],
            cwd=work,
            input=images.tobytes(),
            stdout=subprocess.PIPE,
            check=True,
        )
    predicted = np.frombuffer(result.stdout, dtype=np.uint8)
    if len(predicted) != len(images) or np.any(predicted > 9):
        raise ValueError("Invalid prediction count or digit")
    return predicted


def measure(program, predicted, labels):
    # Both files contain a single Latin-1 string, with escapes counted at source size.
    source = program.decode("latin1")
    (payload,) = [
        n
        for n in ast.walk(ast.parse(program))
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    literal_size = len(ast.get_source_segment(source, payload)) - 2
    matrix = np.bincount(labels.astype(int) * 10 + predicted, minlength=100).reshape(10, 10)
    right = int(np.trace(matrix))
    return {
        "bytes": len(program),
        "code_bytes": len(program) - literal_size,
        "parameter_bytes_in_source": literal_size,
        "packed_parameter_bytes": len(payload.value),
        "sha256": hashlib.sha256(program).hexdigest(),
        "correct": right,
        "errors": len(labels) - right,
        "accuracy": right / len(labels),
        "reached_99_90_percent": right >= TARGET,
        "shortfall": max(0, TARGET - right),
        "confusion": matrix.tolist(),
    }


def verify(hog_only=False):
    images, labels = mnist("test")
    if len(labels) != 10000:
        raise ValueError("Expected all 10,000 test images")
    predictions = {}
    stats = {}
    for name in ("mnist980_hog",) if hog_only else PROGRAMS:
        program = (MODELS / f"{name}.py").read_bytes()
        pred = isolated(program, images)
        predictions[name] = pred
        s = stats[name] = measure(program, pred, labels)
        print(
            f"{name}.py | {s['code_bytes']} + {s['parameter_bytes_in_source']} = {s['bytes']} B | "
            f"{s['correct']}/{len(labels)} = {s['accuracy']:.2%} | {s['errors']} errors | "
            f"{s['shortfall']} short of 99.90%",
            flush=True,
        )
    if hog_only:
        return  # Keep the combined report and CSV intact.
    report = {
        "split": "MNIST test",
        "count": len(labels),
        "byte_limit": LIMIT,
        "target_correct": TARGET,
        "models": stats,
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "test980.json").write_text(json.dumps(report, indent=2) + "\n")
    with (RESULTS / "predictions980.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "label", *PROGRAMS])
        writer.writerows(zip(range(len(labels)), labels, *predictions.values(), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hog-only",
        action="store_true",
        help="Evaluate HOG alone without PyTorch or changes to the combined report",
    )
    verify(parser.parse_args().hog_only)
