"""Original 28x28 MNIST, with separate access to the train and test splits."""

import gzip
import hashlib
import struct
from pathlib import Path
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CHECKSUMS = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def _read(name, shape):
    path = DATA / name
    if path.exists():
        data = path.read_bytes()
    else:
        DATA.mkdir(exist_ok=True)
        with urlopen(
            "https://storage.googleapis.com/cvdf-datasets/mnist/" + name, timeout=90
        ) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Checksum failed for {path}. Remove this file and retry.")
    if not path.exists():
        path.write_bytes(data)
    raw = gzip.decompress(data)
    header = struct.pack(">I" + "I" * len(shape), 2048 + len(shape), *shape)
    if not raw.startswith(header):
        raise ValueError(f"Incorrect IDX header for {name}")
    return np.frombuffer(raw, dtype=np.uint8, offset=len(header)).reshape(shape)


def mnist(split):
    prefix, n = {"train": ("train", 60000), "test": ("t10k", 10000)}[split]
    return (
        _read(prefix + "-images-idx3-ubyte.gz", (n, 28, 28)),
        _read(prefix + "-labels-idx1-ubyte.gz", (n,)),
    )


def development():
    """Deterministic 55k/5k split, including for vocabulary fitting."""
    x, y = mnist("train")
    i = np.random.default_rng(42).permutation(len(y))
    return x[i[:55000]], y[i[:55000]], x[i[55000:]], y[i[55000:]]
