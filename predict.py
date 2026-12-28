"""Recognize one image file or a digit from the MNIST test split."""

import argparse
import runpy

import numpy as np
from PIL import Image, ImageOps

from mnist.dataset import mnist
from mnist.experiments.evaluate import load_model
from mnist.experiments.fisher import paired
from mnist.experiments.tiny import BUDGETS
from mnist.paths import MODELS


def image_input(path):
    """Single digit on a plain light or dark background, scaled and mass-centered."""
    with Image.open(path) as src:
        rgba = ImageOps.exif_transpose(src).convert("RGBA")
        white = Image.new("RGBA", rgba.size, "white")
        gray = np.asarray(Image.alpha_composite(white, rgba).convert("L"))
    border = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    ink = np.abs(gray.astype("f") - np.median(border))
    ink[ink < max(8, ink.max() * 0.08)] = 0
    if not ink.any():
        raise ValueError("No digit visible on the background")
    mask = Image.fromarray((ink * (255 / ink.max())).round().astype("uint8"))
    crop = mask.crop(mask.getbbox())
    size = tuple(max(1, round(20 * k / max(crop.size))) for k in crop.size)
    crop = crop.resize(size, Image.Resampling.LANCZOS)
    a = np.asarray(crop)
    iy, ix = np.indices(a.shape)
    left = round(13.5 - np.average(ix, weights=a))
    top = round(13.5 - np.average(iy, weights=a))
    result = Image.new("L", (28, 28))
    result.paste(crop, (left, top))
    return np.asarray(result)


def predict(x):
    if x.shape != (28, 28) or x.dtype != np.uint8:
        raise ValueError("Expected one 28x28, uint8 MNIST image")
    outputs = {}
    for name in ("packed", "fisher"):
        book, w, bias = load_model(name)
        outputs[name] = int((paired(x[None], book) @ w + bias).argmax())
    for size in BUDGETS:
        f = runpy.run_path(str(MODELS / f"mnist{size}.py"))["f"]
        outputs[f"tiny{size}"] = int(f(x))
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--index", type=int, help="Test set index from 0 to 9999")
    source.add_argument("--image", help="Path to a PNG or JPEG with one digit")
    parser.add_argument(
        "--model",
        choices=("980", "980-hog"),
        help="Use just the selected 980-byte-budget file instead of the original five models",
    )
    args = parser.parse_args()
    if args.image:
        image = image_input(args.image)
    else:
        if not 0 <= args.index < 10000:
            parser.error("Invalid test index")
        images, labels = mnist("test")
        image = images[args.index]
        print("Label", labels[args.index])
    if args.model:
        name = "mnist" + args.model.replace("-", "_")
        classifier = runpy.run_path(str(MODELS / (name + ".py")))["f"]
        print(name, classifier(image))
    else:
        for key, digit in predict(image).items():
            print(key, digit)
