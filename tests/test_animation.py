"""Check the replay against the test data and the packed output layer without a browser."""

import base64
import csv
import json
import unittest

import numpy as np
from PIL import Image

from mnist.dataset import mnist
from mnist.demos.code import core_lines, illustration
from mnist.demos.hog import observe
from mnist.paths import DEMOS, MEDIA, RESULTS, ROOT


class InferenceReplay(unittest.TestCase):
    def test_examples(self):
        html = (DEMOS / "cnn.html").read_text()
        trace, _ = json.JSONDecoder().raw_decode(html.split("const trace=", 1)[1])
        packed = np.array(trace["model"]["bytes"]) - trace["model"]["offset"]
        weights = np.r_[packed % 15, packed // 15] - 7
        self.assertEqual(len(weights), 986)
        head = weights[226:706].reshape(10, 48)
        bias = weights[:10] * 15
        images, labels = mnist("test")
        with (RESULTS / "predictions980.csv").open(newline="") as file:
            table = list(csv.DictReader(file))
        self.assertEqual(len(trace["examples"]), 12)
        for sample in trace["examples"]:
            i = sample["id"]
            self.assertEqual(sample["label"], labels[i])
            views = np.frombuffer(base64.b64decode(sample["views"]), np.uint8).reshape(25, 28, 28)
            np.testing.assert_array_equal(views[12], images[i])
            features = np.mean(sample["pool"], axis=0)
            np.testing.assert_allclose(features, sample["features"], atol=2e-5)
            logits = np.array(sample["scores"])
            self.assertEqual(logits.shape, (49, 10))
            np.testing.assert_array_equal(logits[0], bias)
            np.testing.assert_allclose(logits[-1], head @ features + bias, atol=0.002)
            self.assertEqual(int(logits[-1].argmax()), sample["pred"])
            self.assertEqual(sample["pred"], int(table[i]["mnist980"]))

    def test_non_neural_examples(self):
        html = (DEMOS / "hog.html").read_text()
        trace, _ = json.JSONDecoder().raw_decode(html.split("const trace=", 1)[1])
        packed = np.array(trace["model"]["bytes"])
        self.assertEqual(len(packed), 576)
        weights = (packed // 3 ** np.arange(5)[:, None] % 3).reshape(10, 288)
        images, labels = mnist("test")
        with (RESULTS / "predictions980.csv").open(newline="") as file:
            table = list(csv.DictReader(file))
        self.assertEqual(len(trace["examples"]), 12)
        for sample in trace["examples"]:
            i = sample["id"]
            self.assertEqual(sample["label"], labels[i])
            original = np.frombuffer(base64.b64decode(sample["shears"]), np.uint8).reshape(
                17, 28, 28
            )[0]
            np.testing.assert_array_equal(original, images[i])
            _, recorded = observe(images[i])
            edge = sample["edge"]
            r, c = edge["row"], edge["col"]
            np.testing.assert_allclose(edge["pixels"], recorded["deskew"][r, c - 1 : c + 2])
            left, _, right = edge["pixels"]
            self.assertAlmostEqual((right - left) / 2, recorded["gradient"][1][r, c])
            features = np.array(sample["features"]).reshape(288)
            scores = np.array(sample["scores"])
            self.assertEqual(scores.shape, (49, 10))
            np.testing.assert_allclose(scores[-1], weights @ features)
            self.assertEqual(int(scores[-1].argmax()), sample["pred"])
            self.assertEqual(sample["pred"], int(table[i]["mnist980_hog"]))

    def test_highlighted_function(self):
        self.assertEqual((MEDIA / "classifier.svg").read_text(), illustration())
        english = (ROOT / "README.md").read_text()
        chinese = (ROOT / "README.zh-CN.md").read_text()
        lines = core_lines(english)
        self.assertEqual(lines, core_lines(chinese))
        self.assertEqual([line.split()[0] for line in lines], ["features", "weights", "return"])
        for doc in (english, chinese):
            self.assertIn("demos/media/classifier.svg", doc)
            self.assertEqual(doc.count("<details>"), doc.count("</details>"))
            self.assertNotIn(
                "def f(X):", "".join(part.split("<details>")[0] for part in doc.split("</details>"))
            )
            self.assertNotIn(r"\operatorname", doc)
            self.assertIn(r"\arg\max", doc)

    def test_overview_images(self):
        for suffix in ("", ".zh-CN"):
            readme = (ROOT / f"README{suffix}.md").read_text()
            for model in ("hog", "cnn", "training"):
                file = MEDIA / f"{model}{suffix}.png"
                self.assertIn(f"]({file.relative_to(ROOT)})", readme)
                with Image.open(file) as png:
                    self.assertEqual(png.size, (1600, 900))
                    png.verify()

    def test_readme_animations(self):
        for suffix in ("", ".zh-CN"):
            readme = (ROOT / f"README{suffix}.md").read_text()
            self.assertIn("Jiayi Weng", readme)
            self.assertIn("https://trinkle23897.github.io/beating-neural-nets/", readme)
            for name in ("hog", "cnn"):
                path = f"demos/media/{name}{suffix}.gif"
                self.assertIn(f"]({path})", readme)
                with Image.open(ROOT / path) as gif:
                    self.assertEqual(gif.size, (960, 540))
                    self.assertEqual(gif.n_frames, 360)
                    self.assertEqual(gif.info["loop"], 0)
