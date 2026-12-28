"""Score just the exported program from a fresh directory, with raw pixels over stdin."""

import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mnist.dataset import mnist
from mnist.paths import MODELS

RUNNER = """
import sys, runpy
import numpy as np
predict = runpy.run_path("mnist154.py")["f"]
x = np.frombuffer(sys.stdin.buffer.read(), np.uint8).reshape(-1,28,28)
sys.stdout.buffer.write(bytes(int(predict(sample.copy())) for sample in x))
"""


def verify():
    program = (MODELS / "mnist154.py").read_bytes()
    if len(program) > 154:
        raise ValueError(f"Oversize submission, {len(program)} bytes")
    images, labels = mnist("test")
    with tempfile.TemporaryDirectory() as work:
        (Path(work) / "mnist154.py").write_bytes(program)
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", RUNNER],
            cwd=work,
            input=images.tobytes(),
            stdout=subprocess.PIPE,
            check=True,
        )
    predicted = np.frombuffer(result.stdout, dtype=np.uint8)
    if predicted.shape != labels.shape or np.any(predicted > 9):
        raise ValueError("Invalid prediction count or digit")
    right = int((predicted == labels).sum())
    print(f"{len(program)} bytes, SHA-256 {hashlib.sha256(program).hexdigest()}")
    print(f"MNIST test {right}/{len(labels)} = {right / len(labels):.2%}")
    if right <= 0.9 * len(labels):
        raise SystemExit("Accuracy did not exceed 90%")


if __name__ == "__main__":
    verify()
