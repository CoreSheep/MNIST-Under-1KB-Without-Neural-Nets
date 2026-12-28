"""Reproduce the 980-byte CNN on Apple silicon. The exported file runs on CPU with PyTorch."""

import argparse
import hashlib
import math
from pathlib import Path

import mlx.core as m
import numpy as np
from mlx import nn

from mnist.dataset import development
from mnist.paths import CHECKPOINTS, MODELS
from mnist.train.export import encode_cnn, save

BATCH = 512
EPOCHS = 32
AXIS = m.arange(28, dtype=m.float32) - 13.5


def teacher():
    """Rescale Philleo-993 to the new fixed divisors. See docs/licenses/PHILLEO-LICENSE."""
    payload = (CHECKPOINTS / "philleo993.bin").read_bytes()
    if (
        hashlib.sha256(payload).hexdigest()
        != "9af8736fc611691bf6e318d5d9eec4f34f6f659c2bf346e11b5d5e4ccb69aa31"
    ):
        raise ValueError("Unexpected teacher payload")
    raw = np.frombuffer(payload, dtype=np.uint8).astype("f") - 71
    z, v, h, w, b, u, c = np.split(raw, [10, 226, 706, 778, 786, 978])
    return m.array(
        np.concatenate(
            [
                z / 2,
                v * 0.079368 * 5.8,
                h / 2,
                w,
                b * 0.15962 * 6,
                u * 0.0407925 * 72 / 5.8,
                c * 0.62967,
            ]
        )
    )


def augment(x, amount):
    """Sample each batch position at slightly sheared, translated and scaled coordinates."""
    n = len(x)
    r = m.random.normal((6, n, 1, 1)) * amount
    i, j = AXIS[:, None], AXIS[None, :]
    u = i * (1 + 0.064 * r[0]) + j * 0.105 * r[2] + r[4] + 13.5
    v = j * (1 + 0.075 * r[1]) + i * 0.134 * r[3] + r[5] + 13.5
    u = m.clip(u, 0, 26.99)
    v = m.clip(v, 0, 26.99)
    a = u.astype(m.int32)
    b = v.astype(m.int32)
    r = u - a
    s = v - b
    k = m.arange(n)[:, None, None]
    return (x[k, a, b] * (1 - s) + x[k, a, b + 1] * s) * (1 - r) + (
        x[k, a + 1, b] * (1 - s) + x[k, a + 1, b + 1] * s
    ) * r


def features(p, x):
    _, v, _, w, b, u, c = m.split(p, [10, 226, 706, 778, 786, 978])
    w = w.reshape(8, 1, 3, 3).transpose(0, 2, 3, 1)
    k = (u.reshape(8, 8, 3) @ v.reshape(8, 3, 9)).reshape(8, 8, 3, 3).transpose(0, 2, 3, 1) / 72
    a = nn.relu(m.conv2d(x[:, :, :, None], w, padding=1) + b / 6)
    for _ in range(2):
        for _ in range(2):
            a = nn.relu(a + m.conv2d(a, k, padding=1) + c)
        a = nn.MaxPool2d(2)(a)
    return nn.AvgPool2d((3, 4), (2, 3))(a).transpose(0, 3, 1, 2).reshape(len(x), 48)


def forward(p, x):
    z, _, h, *_ = m.split(p, [10, 226, 706, 778, 786, 978])
    return features(p, x) @ h.reshape(10, 48).T + z * 16


def normalize(s):
    s = s - s.mean(1, keepdims=True)
    return s * m.rsqrt((s * s).mean(1, keepdims=True) + 1e-8)


def loss(p, z, y, c, soft):
    """Progressively turn on rounding, using a straight-through gradient."""
    roundp = m.stop_gradient(m.clip(m.round(p), -7, 7))
    w = p + m.minimum(c, 1.0) * m.stop_gradient(roundp - p)
    regularizer = (c**4) * m.mean((p - roundp) ** 2)
    a = normalize(forward(w, z))
    return (
        0.3 * nn.losses.cross_entropy(a * 5, y, reduction="mean")
        + nn.losses.cross_entropy(a * 2, soft, reduction="mean")
        + regularizer
    )


value_grad = m.value_and_grad(loss)


@m.compile
def step(p, mm, vv, x, y, lr, c, amount, ref):
    z = augment(x, amount)
    s = forward(ref, z)
    s = s - s.mean(1, keepdims=True)
    soft = m.softmax(2 * s * m.rsqrt((s * s).mean(1, keepdims=True) + 1e-8), axis=1)
    l, g = value_grad(p, z, y, c, soft)
    mm = 0.9 * mm + 0.1 * g
    vv = 0.99 * vv + 0.01 * g * g
    p = m.clip(p - lr * mm * m.rsqrt(vv + 1e-10), -7.35, 7.35)
    return p, mm, vv, l


def distill(x, y):
    # Offset of the augmentation stream in the original search.
    m.random.seed(42)
    for _ in range(3):
        m.random.normal((1,))
    rng = np.random.default_rng(42)
    ref = teacher()
    p = ref
    mm = vv = m.zeros_like(p)
    for ep in range(EPOCHS):
        lr = 0.0002 + 0.002 * (1 + math.cos(math.pi * ep / EPOCHS))
        quantization = 0.015 + ep / EPOCHS * 1.28
        data = m.array(rng.permutation(len(y)))
        for i in range(0, len(y) - BATCH, BATCH):
            idx = data[i : i + BATCH]
            p, mm, vv, l = step(
                p, mm, vv, x[idx], y[idx], m.array(lr), m.array(quantization), m.array(0.65), ref
            )
            m.async_eval(p, mm, vv, l)
        print(f"epoch {ep + 1:2d} | loss {l.item():.4f}", flush=True)
    return m.clip(m.round(p), -7, 7)


def mean_features(p, images):
    """Match the 25 zero-padded crops in the standalone f(X)."""
    extract = m.compile(features)
    padded = m.pad(images, [(0, 0), (2, 2), (2, 2)])
    views = []
    for i in range(5):
        for j in range(5):
            crop = padded[:, i : i + 28, j : j + 28]
            a = m.concatenate([extract(p, crop[k : k + 500]) for k in range(0, len(crop), 500)])
            m.eval(a)
            views.append(a)
    return np.array(m.stack(views).reshape(5, 5, len(images), 48).mean((0, 1)))


def refine(p, f, y):
    """One integer coordinate sweep on the final 48 features and bias, training labels only."""
    p = np.array(p).copy()
    w = np.c_[p[226:706].reshape(10, 48), p[:10]]
    x = np.c_[f, np.full(len(y), 16, "f")] * 0.04
    rng = np.random.default_rng(42)
    scores = x @ w.T
    penalty = 0.4
    for c in rng.permutation(10):
        gap = scores[:, c] - np.logaddexp.reduce(np.delete(scores, c, axis=1), axis=1)
        sign = 1 - 2 * (y == c).astype("f")
        for j in rng.permutation(w.shape[1]):
            d = gap * sign
            move = x[:, j] * sign
            inv = 1 / (1 + np.exp(-np.abs(d)))
            prob = np.where(d > 0, inv, 1 - inv)
            grad = (move * prob).sum()
            curvature = (move * move * prob * (1 - prob)).sum() + 2 * penalty
            delta = -np.sign(grad)
            if abs(grad) <= 0.45 * curvature or abs(w[c, j] + delta) > 7:
                continue
            change = (np.logaddexp(0, d + move * delta) - np.logaddexp(0, d)).sum()
            if change + penalty < 0:
                gap += delta * x[:, j]
                w[c, j] += delta
        scores[:, c] = x @ w[c]
    p[226:706] = w[:, :48].flatten()
    p[:10] = w[:, 48]
    return p


def train(path, resume_qat):
    import torch

    torch.set_num_threads(1)
    images, labels, dev, truth = development()
    x = m.array(images, dtype=m.float32) / 255
    if resume_qat:
        raw = (CHECKPOINTS / "qat.bin").read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != "11ed18a19b674520201babfd89d49b8dc99a7a369a955a6f75a1eff0a4110ce8"
        ):
            raise ValueError("Unexpected QAT checkpoint")
        p = m.array(np.frombuffer(raw, dtype="i1"), dtype=m.float32)
    else:
        p = distill(x, m.array(labels, dtype=m.int32))
    w = refine(p, mean_features(p, x), labels)
    save(path, encode_cnn(w), dev, truth)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=MODELS / "retrained980.py")
    parser.add_argument(
        "--resume-qat",
        action="store_true",
        help="Start from the selected 32-epoch checkpoint and refit the final layer",
    )
    args = parser.parse_args()
    train(args.out, args.resume_qat)
