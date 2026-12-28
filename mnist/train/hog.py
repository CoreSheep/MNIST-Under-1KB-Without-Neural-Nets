"""Fit a non-neural, ternary gradient histogram classifier on the training split."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from mnist.dataset import development
from mnist.paths import MODELS
from mnist.train.export import encode_hog, save


def features(images):
    """Vectorized deskew and eight directional responses at 6x6 locations."""
    centers = np.linspace(4, 23, 6)
    pool = np.exp(-(((np.arange(28)[None, :] - centers[:, None]) / 2.7) ** 2)).astype("f")
    directions = np.exp(1j * np.arange(8) * 2 * np.pi / 8).astype("F")[None, :, None, None]
    grid = np.arange(28, dtype="f") - 13.5
    row, col = grid[:, None], grid[None, :]
    output = []
    for i in range(0, len(images), 256):
        x = images[i : i + 256].astype("f")
        slope = (x * row * col).sum((1, 2)) / ((x * row**2).sum((1, 2)) + 1)
        coords = np.broadcast_arrays(
            np.arange(len(x), dtype="f")[:, None, None],
            row + 13.5,
            col + 13.5 + 0.75 * slope[:, None, None] * row,
        )
        x = map_coordinates(x, coords, order=1)
        gy, gx = np.gradient(x, axis=(1, 2))
        response = (directions * (gx + 1j * gy)[:, None]).real.clip(0)
        hist = np.sqrt(pool @ (response**3) @ pool.T)
        hist = hist / np.sqrt((hist**2).sum(1, keepdims=True) + 1e-4)
        output.append(hist.reshape(len(x), -1))
    return np.concatenate(output)


def fit(x, y):
    """Reweight ridge regression to focus on uncertain examples."""
    lab = np.eye(10, dtype="f")[y]
    identity = np.eye(x.shape[1], dtype="f")
    gram = x.T @ x
    w = np.linalg.solve(gram + identity * (gram.trace() / len(gram)) * 0.008, x.T @ (lab - 0.1))
    for _ in range(7):
        error = (1 - 2 * lab) * (x @ w - 0.38)
        weight = 1 / (1 + np.exp(np.clip(-error * 13, -20, 20))) + 0.02
        columns = []
        for j in range(10):
            a = x.T * weight[:, j]
            g = a @ x
            columns.append(
                np.linalg.solve(g + identity * (g.trace() / len(g)) * 0.012, a @ lab[:, j])
            )
        w = 0.6 * w + 0.4 * np.array(columns).T
        w -= w.mean(1, keepdims=True)
    return w


def quantize(x, y, w):
    """Two sweeps over all 2,880 coordinates using a squared hinge loss."""
    rng = np.random.default_rng(42)
    scale = 1.6
    margin = 0.65 / scale
    weights = np.clip(np.rint(w / (w.std() * scale)), -1, 1)
    scores = x @ weights
    columns = x.T.copy()
    for _ in range(2):
        for c in rng.permutation(10):
            rival = np.delete(scores, c, axis=1).max(1)
            sign = 1 - 2 * (y == c).astype("f")
            gap = scores[:, c] - rival
            for i in rng.permutation(len(w)):
                delta = gap - columns[i] * weights[i, c]
                costs = np.array(
                    [
                        (np.maximum(0, (delta + a * columns[i]) * sign + margin) ** 2).sum()
                        for a in [-1, 0, 1]
                    ]
                )
                if costs.min() < costs[int(weights[i, c] + 1)] - 1e-4:
                    weights[i, c] = costs.argmin() - 1
                    gap = delta + weights[i, c] * columns[i]
            scores[:, c] = x @ weights[:, c]
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=MODELS / "retrained980_hog.py")
    args = parser.parse_args()
    images, labels, dev, truth = development()
    x = features(images)
    weights = quantize(x, labels, fit(x, labels))
    save(args.out, encode_hog(weights), dev, truth)
