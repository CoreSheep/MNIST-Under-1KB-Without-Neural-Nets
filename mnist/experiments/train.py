"""Refit all models. The spectral classifier always retains its 5k validation split."""

import argparse
import json
from time import perf_counter

import numpy as np

from mnist.dataset import development, mnist
from mnist.experiments.compress import decode, pack
from mnist.experiments.fisher import features, fit_book, paired, ridge
from mnist.experiments.tiny import BUDGETS, POOL_LAYOUTS, train_tiny
from mnist.experiments.train154 import train as train_spectral
from mnist.paths import MODELS, RESULTS


def run(dev):
    start = perf_counter()
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    stats = {}
    if dev:
        x, y, val, target = development()
    else:
        x, y = mnist("train")
    print("Fitting spectral classifier on 55,000 digits", flush=True)

    def report(name, scores):
        stats[name] = int((scores.argmax(1) == target).sum())
        print(f"{name:30} {stats[name]}/{len(target)}", flush=True)

    spectral_correct = train_spectral(export=not dev)
    if dev:
        stats["tiny154"] = spectral_correct
    print(f"Fitting other classifiers on {len(y):,} digits", flush=True)
    for size, layout in POOL_LAYOUTS.items():
        codes = train_tiny(layout, x, y)
        source = layout.source(codes)
        assert len(source) == BUDGETS[size]
        if dev:
            report(f"tiny{size}", layout.pool(val) @ layout.weights(codes))
        else:
            (MODELS / f"mnist{size}.py").write_bytes(source)
            print(f"Wrote {len(source)} bytes including weights", flush=True)

    book = fit_book(x)
    if dev:
        w, b, *_ = ridge(x.reshape(len(x), -1).astype("f") / 255, y, 0.05)
        report("pixels", (val.reshape(len(val), -1) / 255) @ w + b)
        raw, query = features(x, book), features(val, book)
        for factor in (1.5, 0.25, 0.05):
            w, b, *_ = ridge(raw, y, factor)
            report(f"raw_fisher_{factor}", query @ w + b)
        del raw, query
        query = paired(val, book)
    print("Encoding paired views and solving ridge", flush=True)
    train = paired(x, book)
    w, b, gram, rhs, avg, prior = ridge(train, y, 0.05)
    if dev:
        report("paired_fisher", query @ w + b)
    else:
        np.savez(MODELS / "fisher.npz", **book, w=w, bias=b)
    for step, (codes, scale) in enumerate(pack(w, gram, rhs, passes=3)):
        q = decode(codes, scale)
        bias = prior - avg @ q
        if dev:
            report(f"packed_pass_{step}", query @ q + bias)
    if dev:
        record = {"train": len(y), "holdout": len(target), "correct": stats}
        (RESULTS / "dev.json").write_text(json.dumps(record, indent=2) + "\n")
    else:
        np.savez(MODELS / "packed.npz", **book, codes=codes, scale=scale, bias=bias)
    print(f"Finished in {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="55k fit / 5k validation only")
    run(parser.parse_args().dev)
