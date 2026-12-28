"""Record real CPU tensor values from the shipped classifier and build an offline viewer."""

import base64
import csv
import hashlib
import json

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from mnist.dataset import mnist
from mnist.demos.page import write_page
from mnist.paths import MODELS, RESULTS
from models.mnist980 import f


def bytes64(values):
    return base64.b64encode(np.asarray(values, dtype=np.uint8).tobytes()).decode("ascii")


class Trace(TorchDispatchMode):
    """Observe operations during f(X) without patching or rewriting the model."""

    def __init__(self):
        super().__init__()
        self.maps = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        value = func(*args, **(kwargs or {}))
        op = func._schema.name
        if op == "aten::sub" and value.shape == (493,):
            self.payload = args[0]
            self.offset = int(args[1])
        elif op == "aten::sub" and value.shape == (986,):
            self.weights = value
        elif op == "aten::div" and value.shape == (25, 1, 28, 28):
            self.views = value
        elif op == "aten::convolution" and args[0].shape[1] == 1:
            self.filters, self.bias = args[1:3]
        elif op == "aten::relu":
            self.maps.append(value[12])
        elif op == "aten::max_pool2d_with_indices":
            self.maps.append(value[0][12])
        elif op == "aten::avg_pool2d":
            self.pooled = value
        elif op == "aten::mv":
            self.head, self.features = args[:2]
        elif op == "aten::add" and value.shape == (10,):
            self.intercept = args[1]
            self.scores = value
        return value

    def model(self):
        low, high = self.weights.chunk(2)
        decoded = self.payload - self.offset
        torch.testing.assert_close(decoded % 15 - 7, low)
        torch.testing.assert_close(decoded // 15 - 7, high)
        return {
            "bytes": self.payload.int().tolist(),
            "offset": self.offset,
            "filters": self.filters.reshape(8, 9).int().tolist(),
            "bias": self.bias.tolist(),
        }

    def example(self, index, image, label, prediction):
        if [m.shape[-1] for m in self.maps] != [28, 28, 28, 14, 14, 14, 7]:
            raise ValueError("Unexpected feature map shapes")
        crops = (self.views[:, 0] * 255).round().byte().numpy()
        padded = np.pad(image, 2)
        for k, view in enumerate(crops):
            i, j = divmod(k, 5)
            np.testing.assert_array_equal(view, padded[i : i + 28, j : j + 28])
        torch.testing.assert_close(self.features, self.pooled.mean(0).flatten())
        partials = (self.head * self.features).cumsum(1) + self.intercept[:, None]
        torch.testing.assert_close(partials[:, -1], self.scores, atol=0.001, rtol=1e-5)
        if int(self.scores.argmax()) != prediction:
            raise ValueError("Recorded scores disagree with f(X)")
        partials[:, -1] = self.scores

        # The color scale is local to each channel. Keep unscaled values for readouts.
        maps = []
        for plane in self.maps:
            peak = plane.amax((1, 2), keepdim=True).clamp(min=1e-8)
            maps.append(bytes64((255 * torch.sqrt(plane / peak)).round().numpy()))
        # Pick active locations in four real filters, retaining the numerical computation.
        focus = []
        for channel in (0, 2, 4, 6):
            activation = self.maps[0][channel]
            pos = int(activation[1:27, 1:27].argmax())
            row, col = pos // 26 + 1, pos % 26 + 1
            patch = self.views[12, 0, row - 1 : row + 2, col - 1 : col + 2]
            dot = (patch * self.filters[channel, 0]).sum()
            torch.testing.assert_close((dot + self.bias[channel]).relu(), activation[row, col])
            focus.append([channel, row, col, float(dot), float(activation[row, col])])
        return {
            "id": index,
            "label": int(label),
            "pred": prediction,
            "views": bytes64(crops),
            "maps": maps,
            "focus": focus,
            "pool": self.pooled.reshape(25, 48).numpy().round(5).tolist(),
            "features": self.features.tolist(),
            "scores": torch.cat((self.intercept[None], partials.T)).tolist(),
        }


def collect():
    report = json.loads((RESULTS / "test980.json").read_text())["models"]["mnist980"]
    program = (MODELS / "mnist980.py").read_bytes()
    if hashlib.sha256(program).hexdigest() != report["sha256"]:
        raise ValueError("Re-evaluate the classifier first")
    with (RESULTS / "predictions980.csv").open(newline="") as file:
        expected = list(csv.DictReader(file))
    x, y = mnist("test")
    first = [int(np.flatnonzero(y == digit)[0]) for digit in range(10)]
    samples = []
    model = None
    for i in [*first, 95, 358]:
        with Trace() as trace:
            predicted = f(x[i])
        if predicted != int(expected[i]["mnist980"]) or int(y[i]) != int(expected[i]["label"]):
            raise ValueError(f"Stale test data at index {i}")
        if model is not None and model != trace.model():
            raise ValueError("Weights changed between inputs")
        model = trace.model()
        samples.append(trace.example(i, x[i], y[i], predicted))
        print(f"#{i:04d}   label {y[i]}   f(X) = {predicted}")
    return {"model": {**model, "accuracy": report["accuracy"]}, "examples": samples}


def build():
    torch.set_num_threads(1)
    write_page("cnn", collect())


if __name__ == "__main__":
    build()
