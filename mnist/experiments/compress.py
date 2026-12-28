"""One byte for three classifier weights, using Revo3's int64 construction."""

import numpy as np

from mnist.experiments.tiny import powers


def decode(codes, scale):
    return (
        (powers(codes, 15, 3).astype("f") * scale[None, :, None])
        .transpose(0, 2, 1)
        .reshape(-1, len(scale))
    )


def pack(w, gram, rhs, passes=3):
    """Coordinate descent on exactly the same penalized least-squares objective."""
    d, classes = w.shape
    table = powers(np.arange(256), 15, 3).astype("f")
    scale = 2.4 * w.std(0)
    candidates = scale[:, None, None] * table
    norms = (table**2).sum(1)
    # Nearest code initialization, using ||c||^2 - 2 c.w.
    blocks = w.T.reshape(classes, d // 3, 3) / scale[:, None, None]
    codes = (norms - 2 * blocks @ table.T).argmin(-1).T.astype("uint8")
    yield codes.copy(), scale
    rng = np.random.default_rng(42)
    # Keep one contiguous residual per class for cheap rank-three updates.
    for _ in range(passes):
        approx = decode(codes, scale).T.copy()
        residual = (approx @ gram - rhs.T).copy()
        for i in rng.permutation(d // 3):
            s = slice(3 * i, 3 * i + 3)
            block = gram[s, s]
            # For fixed coordinates outside s, choose the exact minimizer
            # among 256 triples, independently for each of the 10 classes.
            linear = (residual[:, s] - approx[:, s] @ block) * (2 / scale[:, None])
            cost = (table @ block * table).sum(1) + linear @ table.T
            codes[i] = cost.argmin(1)
            new = candidates[np.arange(classes), codes[i]]
            residual += (new - approx[:, s]) @ gram[s, :]
            approx[:, s] = new
        yield codes.copy(), scale
