"""Small CPU Fisher-vector encoder for grayscale handwritten digits."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def patches(images):
    """Signed orientation histograms on a 12x12 grid, 3x3 cells per patch."""
    x = images.astype(np.float32) / 255
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gx[:, :, 1:-1] = x[:, :, 2:] - x[:, :, :-2]
    gy[:, 1:-1] = x[:, 2:] - x[:, :-2]
    d1 = (gx + gy) * np.float32(2**-0.5)
    d2 = (gy - gx) * np.float32(2**-0.5)
    # Pool edges with separable tent filters, spaced two pixels apart.
    centers = np.arange(2.5, 26, 2, dtype=np.float32)
    tent = np.maximum(0, 1 - abs(centers[:, None] - np.arange(28, dtype=np.float32)) / 4)
    h = np.stack(
        [tent @ np.maximum(0, g) @ tent.T for g in (gx, d1, gy, d2, -gx, -d1, -gy, -d2)], axis=-1
    )
    # Take every other cell within each patch to cover a larger area.
    p = sliding_window_view(h, (5, 5), (1, 2))[..., ::2, ::2]
    p = p.reshape(len(x), 64, 72)
    return np.sqrt(p / (p.sum(axis=2, keepdims=True) + 0.5))


def project(p, book):
    """Append position so that upper and lower loops are distinguishable."""
    z = (p - book["center"]) @ book["axes"]
    a = np.linspace(-1.6, 1.6, 8, dtype=np.float32)
    xy = np.stack(np.meshgrid(a, a), -1).reshape(64, 2)
    return np.concatenate([z, np.broadcast_to(xy, (*z.shape[:2], 2))], axis=-1)


def posterior(z, mu, var, prob):
    """Diagonal GMM posteriors, ignoring the common Gaussian constant."""
    inv = 1 / var
    b = np.log(prob) - 0.5 * (np.log(var) + mu**2 * inv).sum(axis=1)
    logits = z @ (mu * inv).T - 0.5 * ((z * z) @ inv.T) + b
    logits -= logits.max(axis=-1, keepdims=True)
    np.exp(logits, out=logits)
    logits /= logits.sum(axis=-1, keepdims=True)
    return logits


def fit_book(images, components=128, dims=24, seed=42, steps=20):
    """Fit PCA and a diagonal Gaussian mixture with expectation maximization."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(images), size=min(len(images), 2048), replace=False)
    p = np.concatenate([patches(images[i]) for i in np.array_split(ids, 8)])
    flat = p.reshape(-1, p.shape[-1])
    center = flat.mean(0, dtype=np.float64).astype(np.float32)
    cov = np.cov(flat, rowvar=False)
    vals, axes = np.linalg.eigh(cov)
    # Eigenvalues are ascending. Keep the top 22 PCs and reserve two slots for x,y.
    keep = slice(None, -(dims - 2) - 1, -1)
    axes = axes[:, keep] / np.sqrt(vals[keep] + 0.001)
    book = {"center": center, "axes": axes.astype(np.float32)}
    z = project(p, book).reshape(-1, dims)
    mu = z[rng.choice(len(z), components, replace=False)]
    var = np.ones_like(mu)
    prob = np.full(components, 1 / components, np.float32)
    for _ in range(steps):
        q = posterior(z, mu, var, prob)
        n = q.sum(axis=0, dtype=np.float64).astype(np.float32).clip(1e-5)
        mu = (q.T @ z) / n[:, None]
        var = ((q.T @ (z * z)) / n[:, None] - mu**2).clip(0.05)
        prob = n / n.sum()
    return dict(**book, mu=mu, var=var, prob=prob)


def encode(images, book):
    z = project(patches(images), book)
    mu, var, prob = (book[key] for key in ("mu", "var", "prob"))
    q = posterior(z.reshape(-1, z.shape[-1]), mu, var, prob)
    q = q.reshape(len(z), z.shape[1], -1).transpose(0, 2, 1)
    count = q.sum(2, keepdims=True)
    first, second = q @ z, q @ (z * z)
    u = (first - count * mu) / np.sqrt(var)
    v = ((second - 2 * mu * first + count * mu**2) / var - count) * np.float32(2**-0.5)
    fv = np.concatenate([u, v], axis=-1) / np.sqrt(prob[:, None])
    fv = fv.reshape(len(z), -1)
    return unit(np.sign(fv) * np.sqrt(abs(fv)))


def features(images, book, batch=256):
    width = book["mu"].size * 2
    out = np.empty((len(images), width), np.float32)
    for i in range(0, len(images), batch):
        out[i : i + batch] = encode(images[i : i + batch], book)
    return out


def ridge(x, y, factor=1.5):
    """Regularize by a multiple of the average diagonal, leaving bias free."""
    avg = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    labels = np.eye(10, dtype=np.float32)[y]
    prior = labels.mean(0)
    gram = x.T @ x - len(y) * np.outer(avg, avg)
    rhs = x.T @ (labels - prior)
    gram.flat[:: len(gram) + 1] += factor * np.trace(gram) / len(gram)
    w = np.linalg.solve(gram.astype(np.float64), rhs).astype(np.float32)
    return w, prior - avg @ w, gram, rhs, avg, prior


def deskew(images):
    """Remove 80% of estimated horizontal shear about the image center."""
    from scipy.ndimage import map_coordinates

    a = np.arange(28, dtype=np.float32) - 13.5
    i, j = a[:, None], a[None, :]
    slope = (images * (i * j)).sum((1, 2)) / ((images * (i * i)).sum((1, 2)) + 1)
    src = j + 13.5 + 0.8 * slope[:, None, None] * i
    coords = np.broadcast_arrays(np.arange(len(images), dtype="f")[:, None, None], i + 13.5, src)
    return map_coordinates(images, coords, order=1)


def paired(images, book, batch=256):
    """Keep both the original handwriting and a tilt-normalized view."""
    out = np.empty((len(images), book["mu"].size * 2), np.float32)
    for i in range(0, len(images), batch):
        x = images[i : i + batch]
        out[i : i + batch] = unit(encode(x, book) + encode(deskew(x), book))
    return out
