"""Generate standalone NumPy classifiers from a printable byte per weight group."""

from dataclasses import dataclass

import numpy as np

PRINTABLE = np.array([i for i in range(32, 127) if i not in (39, 92)])


def powers(codes, start, length):
    """Match NumPy's signed int64 wraparound before converting to float."""
    exponent = np.arange(start, start + length, dtype=np.int64)
    return (np.asarray(codes, np.int64)[..., None] ** exponent) / float(2**63)


@dataclass(frozen=True)
class Layout:
    rows: int
    cols: int
    start: int
    groups: int
    height: int = 4
    width: int = 4

    def pool(self, images):
        h, w = self.height, self.width
        top, left = (28 - self.rows * h) // 2, (28 - self.cols * w) // 2
        crop = images[:, top : 28 - top, left : 28 - left]
        grid = crop.reshape(len(images), self.rows, h, self.cols, w)
        return grid.mean((2, 4)).reshape(len(images), -1).astype("f") / 255

    @property
    def length(self):
        return self.rows * self.cols // self.groups

    def source(self, codes):
        """Generate exact bytes. Inputs are raw uint8 arrays of shape (28, 28)."""
        seed = bytes(codes.astype("uint8").flat).decode("ascii")
        h, w = self.height, self.width
        top, left = (28 - self.rows * h) // 2, (28 - self.cols * w) // 2
        crop = ""
        if top or left:
            rows = f"{top}:{28 - top}" if top else ":"
            cols = f",{left}:{28 - left}" if left else ""
            crop = f"[{rows}{cols}]"
        pool = f"x{crop}.reshape({self.rows},{h},{self.cols},{w}).mean((1,3))"
        if left:
            pool = pool.replace("mean", "sum")
        weights = f"([*b'{seed}']**c_[{self.start}:{self.start + self.length}])"
        if self.groups > 1:
            weights += f".reshape({self.rows * self.cols},-1)"
        return f"from numpy import*\nf=lambda x:argmax({pool}.flat@{weights})".encode()

    def weights(self, codes):
        return powers(codes, self.start, self.length).transpose(2, 0, 1).reshape(-1, 10)


def search(layout, images, y, seed=42, passes=(4000, 8000, 16000, 20000)):
    """Minimize multiclass log loss by exact enumeration at each byte coordinate."""
    x = layout.pool(images)
    rng = np.random.default_rng(seed)
    chars = PRINTABLE
    table = powers(chars, layout.start, layout.length).astype("f")
    # A small grouped linear teacher initializes the search.
    labels = np.eye(10, dtype="f")[y]
    w = np.linalg.solve(x.T @ x + 0.001 * len(y) * np.eye(x.shape[1]), x.T @ (labels - 0.1))
    w = w.reshape(layout.length, layout.groups, 10).transpose(1, 2, 0)
    w *= 0.42 / w.std()
    ids = ((w[:, :, None] - table) ** 2).sum(-1).argmin(-1)
    for count in passes:
        idx = rng.choice(len(y), min(count, len(y)), replace=False)
        z = x[idx].reshape(len(idx), layout.length, layout.groups).transpose(2, 0, 1).copy()
        target = labels[idx]
        scores = x[idx] @ layout.weights(chars[ids]).astype("f")
        for k in rng.permutation(ids.size):
            g, c = divmod(k, 10)
            other = np.log(np.exp(np.delete(scores, c, axis=1) * 3).sum(1))
            candidates = z[g] @ table.T
            candidates += (scores[:, c] - candidates[:, ids[g, c]])[:, None]
            delta = (candidates * 3 - other[:, None]) * (1 - 2 * target[:, c, None])
            # log(1+exp(delta)) for positives and negatives with opposite signs.
            np.exp(delta.clip(-70, 70), out=delta)
            np.log1p(delta, out=delta)
            ids[g, c] = delta.sum(axis=0, dtype=np.float64).argmin()
            scores[:, c] = candidates[:, ids[g, c]]
    return chars[ids]


def polish(layout, images, y, codes, passes=3):
    """Keep only changes that improve training-set top-1 after log-loss search."""
    x = layout.pool(images)
    chars = PRINTABLE
    table = powers(chars, layout.start, layout.length).astype("f")
    z = x.reshape(len(x), layout.length, layout.groups).transpose(2, 0, 1).copy()
    codes = codes.copy()
    scores = x @ layout.weights(codes).astype("f")
    rng = np.random.default_rng(42)
    for _ in range(passes):
        for k in rng.permutation(codes.size):
            g, c = divmod(k, 10)
            other = scores.copy()
            other[:, c] = -np.inf
            best = other.argmax(1)
            mask = (y == c) | (y == best)
            threshold = other.max(1)[mask]
            ids = np.searchsorted(chars, codes[g, c])
            cand = z[g, mask] @ table.T
            cand += (scores[mask, c] - cand[:, ids])[:, None]
            good = (cand > threshold[:, None]) == (y[mask, None] == c)
            counts = good.sum(0)
            nxt = counts.argmax()
            if counts[nxt] > counts[ids]:
                scores[:, c] += z[g] @ (table[nxt] - table[ids])
                codes[g, c] = chars[nxt]
    return codes


POOL_LAYOUTS = {"103": Layout(7, 7, 11, 1), "154_v1": Layout(7, 4, 9, 4)}
BUDGETS = {"154": 154, "154_v1": 154, "103": 103}


def train_tiny(layout, images, y):
    x = layout.pool(images)
    best, count = None, -1
    for seed in range(42, 45):
        init = search(layout, images, y, seed)
        codes = polish(layout, images, y, init)
        correct = np.count_nonzero((x @ layout.weights(codes)).argmax(1) == y)
        if correct > count:
            best, count = codes, correct
    return best
