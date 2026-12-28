"""Regression tests for the shipped models and their training primitives."""

import ast
import hashlib
import json
import runpy
import unittest

import numpy as np

from mnist.dataset import mnist
from mnist.experiments.compress import decode, pack
from mnist.experiments.evaluate import load_model
from mnist.experiments.fisher import paired, posterior, ridge
from mnist.experiments.tiny import BUDGETS, powers
from mnist.experiments.train154 import features as spectral_features
from mnist.paths import MODELS, RESULTS


class Classifiers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.images, cls.y = mnist("test")
        cls.report = json.loads((RESULTS / "test.json").read_text())["models"]
        cls.pred = np.genfromtxt(RESULTS / "predictions.csv", names=True, delimiter=",", dtype=int)

    def test_artifacts_match_report(self):
        np.testing.assert_array_equal(self.y, self.pred["label"])
        np.testing.assert_array_equal(self.pred["index"], np.arange(10000))
        for name, result in self.report.items():
            path = MODELS / (
                name.replace("tiny", "mnist") + ".py" if name.startswith("tiny") else name + ".npz"
            )
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), result["sha256"])
            self.assertEqual(result["bytes"], path.stat().st_size)
            self.assertEqual(result["correct"], (self.pred[name] == self.y).sum())
            m = np.zeros((10, 10), int)
            np.add.at(m, (self.y, self.pred[name]), 1)
            np.testing.assert_array_equal(m, result["confusion"])

    def test_overflow(self):
        codes = [0, 7, 18, 63, 117, 200, 255]
        expected = [[((c**p + 2**63) % 2**64 - 2**63) / 2**63 for p in (15, 16, 17)] for c in codes]
        np.testing.assert_array_equal(powers(codes, 15, 3), expected)

    def test_standalone(self):
        for size, budget in BUDGETS.items():
            path = MODELS / f"mnist{size}.py"
            self.assertEqual(len(path.read_bytes()), budget)
            classify = runpy.run_path(str(path))["f"]
            got = [classify(x) for x in self.images[:100]]
            np.testing.assert_array_equal(got, self.pred[f"tiny{size}"][:100])

    def test_spectral_budget_and_predictions(self):
        path = MODELS / "mnist154.py"
        program = path.read_bytes()
        self.assertTrue(program.isascii())
        self.assertEqual(len(program), 154)
        (payload,) = [
            term.value
            for term in ast.walk(ast.parse(program))
            if isinstance(term, ast.Constant) and isinstance(term.value, bytes)
        ]
        self.assertEqual(len(payload), 48)
        predicted = self.pred["tiny154"]
        self.assertGreater((predicted == self.y).mean(), 0.90)
        samples = self.images[::23]
        weights = powers(list(payload), 11, 10)
        approx = (spectral_features(samples) @ weights).argmax(1)
        np.testing.assert_array_equal(approx, predicted[::23])
        f = runpy.run_path(str(path))["f"]
        np.testing.assert_array_equal([f(img.copy()) for img in samples], approx)

    def test_independent_inputs(self):
        indices = [0, 2, 247, 447, 1182, 9000]
        for name in ("packed", "fisher"):
            book, w, bias = load_model(name)
            x = self.images[indices]
            together = paired(x, book)
            single = paired(x, book, batch=1)
            self.assertEqual(together.shape, (len(x), 6144))
            np.testing.assert_allclose(single, together, atol=1e-5)
            np.testing.assert_array_equal((single @ w + bias).argmax(1), self.pred[name][indices])

    def test_posterior(self):
        book, _, _ = load_model("packed")
        z = np.random.default_rng(42).normal(size=(6, 24))
        mu, var, prob = (book[k] for k in ("mu", "var", "prob"))
        density = np.exp(-0.5 * ((z[:, None] - mu) ** 2 / var + np.log(var)).sum(-1)) * prob
        np.testing.assert_allclose(
            posterior(z, mu, var, prob), density / density.sum(1, keepdims=True), atol=1e-5
        )

    def test_discrete_updates_reduce_loss(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(500, 60)).astype("f")
        y = rng.integers(10, size=len(x))
        w, _, gram, rhs, _, _ = ridge(x, y, 0.05)
        losses = []
        for codes, scale in pack(w, gram, rhs):
            delta = decode(codes, scale) - w
            losses.append(np.sum(delta * (gram @ delta)))
        self.assertTrue(np.all(np.diff(losses) <= 1e-5))
        self.assertLess(losses[-1], losses[0])


if __name__ == "__main__":
    unittest.main()
