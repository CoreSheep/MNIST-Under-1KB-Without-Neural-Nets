"""Independent checks for the two complete 980-byte-budget Python submissions."""

import ast
import importlib.util
import inspect
import json
import runpy
import unittest

import numpy as np

from mnist.dataset import mnist
from mnist.paths import MODELS, RESULTS
from mnist.train.export import encode_cnn, encode_hog
from mnist.verify import LIMIT, PROGRAMS, isolated, measure


def unpack(program):
    """Decode the single string using the submission's own literal offset."""
    tree = ast.parse(program)
    (payload,) = [
        n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    data = np.array(list(map(ord, payload)))
    if len(data) == 493:
        (offset,) = [
            n.right.value
            for n in ast.walk(tree)
            if isinstance(n, ast.BinOp)
            and isinstance(n.op, ast.Sub)
            and isinstance(n.left, ast.Call)
            and isinstance(n.left.func, ast.Name)
            and n.left.func.id == "Tensor"
        ]
        pairs = data - offset
        return np.concatenate([pairs % 15, pairs // 15]) - 7
    return (data // 3 ** np.arange(5)[:, None] % 3 - 1).reshape(10, 288).T


class Budget980(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.labels = mnist("test")
        cls.report = json.loads((RESULTS / "test980.json").read_text())
        cls.table = np.genfromtxt(
            RESULTS / "predictions980.csv", names=True, delimiter=",", dtype=int
        )

    def test_artifacts(self):
        self.assertEqual(self.report["count"], 10000)
        np.testing.assert_array_equal(self.table["index"], np.arange(10000))
        np.testing.assert_array_equal(self.table["label"], self.labels)
        for name, encoder in zip(PROGRAMS, [encode_cnn, encode_hog], strict=True):
            program = (MODELS / f"{name}.py").read_bytes()
            self.assertLessEqual(len(program), 980)
            self.assertEqual(encoder(unpack(program)), program)
            stats = measure(program, self.table[name], self.labels)
            self.assertEqual(stats, self.report["models"][name])
            self.assertEqual(stats["shortfall"], max(0, stats["errors"] - 10))

    def test_reject_oversize(self):
        with self.assertRaisesRegex(ValueError, "Oversize"):
            isolated(b" " * (LIMIT + 1), self.images[:1])

    def check_function(self, name):
        f = runpy.run_path(str(MODELS / f"{name}.py"))["f"]
        self.assertEqual(str(inspect.signature(f)), "(X)")
        indices = np.r_[
            np.arange(0, 10000, 313), np.flatnonzero(self.table[name] != self.labels)[:12]
        ]
        for k in indices[::-1]:
            x = self.images[k].copy()
            output = f(x)
            self.assertIs(type(output), int)
            self.assertEqual(output, self.table[name][k])
            np.testing.assert_array_equal(x, self.images[k])
        for x in (
            self.images[0, :, ::-1],
            np.zeros((28, 28), np.uint8),
            np.full((28, 28), 255, np.uint8),
        ):
            self.assertIn(f(x), range(10))
            self.assertEqual(f(x), f(x.copy()))

    def test_hog_interface(self):
        self.check_function("mnist980_hog")

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "Install requirements-980.txt for PyTorch"
    )
    def test_cnn_interface(self):
        import torch

        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            self.check_function("mnist980")
        finally:
            torch.set_num_threads(previous)
