"""Reproduce the 154-byte callable. No test data or published weights are used."""

import ctypes as C
import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from mnist.dataset import development
from mnist.experiments.tiny import PRINTABLE, powers
from mnist.paths import MODELS, RESULTS

# Removing the six spatial DC terms frees room for the callable definition.
# One character generates ten class weights for one spectral coordinate.
TABLE = powers(PRINTABLE, 11, 10).astype("f")
TABLE -= TABLE.mean(1, keepdims=True)


def source(codes):
    payload = PRINTABLE[codes].astype("u1").tobytes()
    data = (
        b"from numpy import*\nd=gradient\nf=lambda X:argmin([*b'"
        + payload
        + b"']**c_[11:21]@fft.irfftn(X*d(d(X))).T[:3,:3].flat[6:])"
    )
    if len(data) != 154 or not data.isascii():
        raise ValueError("Expected exactly 154 ASCII bytes")
    return data


def features(images):
    """Vectorize the inference expression without differentiating along the batch."""
    chunks = []
    for i in range(0, len(images), 250):
        x = images[i : i + 250]
        g = np.stack(np.gradient(x, axis=(1, 2)), axis=1)
        d = np.stack(np.gradient(g, axis=(1, 2, 3)), axis=1)
        f = np.fft.irfftn(x[:, None, None] * d, axes=(1, 2, 3, 4))
        raw = f.transpose(0, 4, 3, 2, 1)[:, :3, :3].reshape(len(x), 54)
        chunks.append(raw[:, 6:].astype("f"))
    z = np.concatenate(chunks)
    # Positive scaling has no effect on the winner. Negate so training uses argmax.
    return -z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def compile_search(directory):
    path = Path(directory) / "anneal.so"
    flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-ffast-math",
            "-std=c++17",
            flag,
            "-fPIC",
            str(Path(__file__).with_name("anneal.cpp")),
            "-o",
            str(path),
        ],
        check=True,
    )
    lib = C.CDLL(str(path))
    fp = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    ip = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.solve.argtypes = [C.c_int] * 5 + [C.c_float, fp, fp, fp, ip, ip, fp]
    lib.solve.restype = None
    lib.refine.argtypes = [C.c_int] * 5 + [C.c_float] * 3 + [fp, fp, ip, ip]
    lib.refine.restype = C.c_double
    return lib


def sample(lib, h, g, codes, runs, sweeps, heat, seed):
    n = len(codes)
    out = np.empty((runs, n), "i")
    cost = np.empty(runs, "f")
    lib.solve(
        n,
        len(TABLE),
        runs,
        sweeps,
        seed,
        heat,
        TABLE,
        np.ascontiguousarray(h, "f"),
        np.ascontiguousarray(g, "f"),
        np.ascontiguousarray(codes, "i"),
        out,
        cost,
    )
    return out[np.argsort(cost)]


def score(x, y, items, temperature):
    """Evaluate the actual multiclass log loss and accuracy of proposed strings."""
    scores = x @ TABLE[items].transpose(1, 0, 2).reshape(x.shape[1], -1)
    scores = scores.reshape(len(y), len(items), 10)
    actual = scores[np.arange(len(y)), :, y]
    delta = (scores - actual[:, :, None]) / temperature
    return (
        np.log(np.exp(delta.clip(-70, 70)).sum(2)).mean(0),
        (scores.argmax(2) == y[:, None]).mean(0),
    )


def initialize(lib, x, y, seed):
    """Quadratic pairwise loss around zero. '@' has zero int64 powers here."""
    z = x[:12000]
    n, d = z.shape
    g = np.zeros((10, d), "f")
    h = np.zeros((10, 10, d, d), "f")
    for c in range(10):
        a = z[y[:n] == c]
        p = np.full((len(a), 10), 0.5, "f")
        p[:, c] = 0
        cx = p.T @ a
        g += cx
        g[c] -= cx.sum(0)
        curv = p * (1 - p) / 0.16
        u = a.T @ (curv.T[:, :, None] * a)
        h[c] -= u
        h[:, c] -= u
        h[c, c] += u.sum(0)
        h[np.arange(10), np.arange(10)] += u
    h = h.transpose(2, 0, 3, 1).copy() / n
    g = g.T.copy() / n
    codes = np.full(d, np.searchsorted(PRINTABLE, 64))
    candidates = np.vstack(
        [
            sample(lib, h * k, g, codes, 40, 250, 0.024, seed + j)
            for j, k in enumerate([0.21, 0.29, 0.37, 0.45])
        ]
    )
    rankings = []
    for i in range(0, len(candidates), 20):
        loss, acc = score(x[:5000], y[:5000], candidates[i : i + 20], 0.04)
        rankings.extend(loss - acc)
    return candidates[np.argmin(rankings)]


def local_loss(a, y, scores, temperature):
    """Local quadratic used only for discrete proposals. No gradient updates."""
    p = scores / temperature
    p -= p.max(1, keepdims=True)
    np.exp(p, out=p)
    p /= p.sum(1, keepdims=True)
    h = np.empty((10, 10, a.shape[1], a.shape[1]), "f")
    for j in range(10):
        coef = -p[:, j, None] * p[:, j:]
        coef[:, 0] += p[:, j]
        block = a.T @ (coef.T[:, :, None] * a)
        h[j, j:] = block
        h[j:, j] = block
    h = h.transpose(2, 0, 3, 1).copy() / (temperature * len(y))
    p[np.arange(len(y)), y] -= 1
    return h, a.T @ p / len(y)


def search(lib, x, y, codes, seed):
    rng = np.random.default_rng(seed)
    n = len(codes)
    for i in range(300):
        temperature = 0.026 + 0.028 * rng.random()
        idx = rng.choice(len(y), 5200, replace=False)
        z = x[idx]
        h, g = local_loss(z, y[idx], z @ TABLE[codes], temperature)
        h *= rng.uniform(0.72, 1.4)
        heat = 0.005 * (0.47 ** (i % 6)) + 0.00004
        size = int(rng.uniform(0.25, 1) * n) if i % 3 else n
        items = [codes]
        h.reshape(n * 10, -1).flat[:: n * 10 + 1] += 10 ** rng.uniform(-5, -3)
        for j in range(2):
            sel = rng.permutation(n)[:size]
            trial = sample(
                lib, h[sel][:, :, sel], g[sel], codes[sel], 6, 120, heat, seed * 1000 + i * 3 + j
            )
            proposals = np.tile(codes, (len(trial), 1))
            proposals[:, sel] = trial
            items.extend(proposals)
        items = np.unique(items, axis=0)
        if len(items) > 1:
            loss, acc = score(x[:24000], y[:24000], items, 0.036)
            codes = items[(loss - (2 + 6 * (i / 299)) * acc).argmin()]
    return codes


def polish(lib, x, y, codes, seed, stages):
    rng = np.random.default_rng(seed)
    for i, (count, steps, heat, margin, penalty) in enumerate(stages):
        idx = rng.choice(len(y), size=count, replace=False)
        trial = codes.copy()
        lib.refine(
            len(codes),
            len(TABLE),
            count,
            steps,
            seed * 100 + i,
            heat,
            margin,
            penalty,
            TABLE,
            np.ascontiguousarray(x[idx].T, "f"),
            y[idx].astype("i"),
            trial,
        )
        loss, acc = score(x, y, np.array([codes, trial]), 0.039)
        if acc[1] - loss[1] * 0.03 > acc[0] - loss[0] * 0.03:
            codes = trial
    return codes


def train(export=True):
    start = perf_counter()
    x, y, v, t = development()
    a, b = features(x), features(v)
    stats = {}

    def report(stage, codes):
        w = TABLE[codes]
        stats[stage] = {
            "train_correct": int(((a @ w).argmax(1) == y).sum()),
            "validation_correct": int(((b @ w).argmax(1) == t).sum()),
        }
        print(stage, stats[stage], round(perf_counter() - start, 1), "s", flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        lib = compile_search(tmp)
        codes = initialize(lib, a, y, 81)
        report("initialize", codes)
        codes = search(lib, a, y, codes, 81)
        report("search", codes)
        codes = polish(
            lib,
            a,
            y,
            codes,
            91,
            [(6144, 100000, 0.0015, 0.055, 1.3)] * 6
            + [(6144, 100000, 0.0015, 0.019, 0.4)] * 2
            + [(24000, 40000, 0.00045, 0.019, 0.4)] * 2,
        )
        report("refine", codes)
        codes = polish(lib, a, y, codes, 103, [(10000, 150000, 0.0008, 0.030, 0.55)] * 4)
        report("final", codes)
    data = source(codes)
    with tempfile.TemporaryDirectory() as tmp:
        program = Path(tmp) / "mnist154.py"
        program.write_bytes(data)
        classify = runpy.run_path(str(program))["f"]
    literal = np.array([classify(image) for image in v])
    np.testing.assert_array_equal(literal, (b @ TABLE[codes]).argmax(1))
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if export:
        (MODELS / "mnist154.py").write_bytes(data)
        record = {"train": len(y), "validation": len(t), "bytes": len(data), "stages": stats}
        (RESULTS / "dev154.json").write_text(json.dumps(record, indent=2) + "\n")
    return int((literal == t).sum())


if __name__ == "__main__":
    train()
