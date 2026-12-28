"""Generate the two single-file MNIST classifiers. Both sources include their parameters."""

from pathlib import Path

import numpy as np

LIMIT = 980
OUTPUT = Path(__file__).resolve().parent / "results"

# Residual block adapted from Joe Philleo's Philleo-993 (see PHILLEO-LICENSE).
# Divisors 73 and 15 replace 72 and 16 after development-set calibration.
# The low-rank kernel is expanded once and reused for all four convolutions.
CNN = """#coding:L1
from torch.nn.functional import*
def f(X):
 a=Tensor([*map(ord,DATA)])-OFFSET
 a=torch.cat([a%15,a//15])-7
 x=unfold(Tensor(X.copy())[None],28,1,2).T.view(25,1,28,28)/255
 z,v,h,w,b,u,c=a.split([10,216,480,72,8,192,8])
 x=conv2d(x,w.view(8,1,3,3),b/6,1,1).relu()
 k=(u.view(8,8,3)@v.view(8,3,9)).view(8,8,3,3)/73
 for i in 0,0:
  for j in 0,0:x=(x+conv2d(x,k,c,1,1)).relu()
  x=max_pool2d(x,2)
 return int((h.view(10,48)@avg_pool2d(x,(3,4),(2,3)).mean(0).flatten()+z*15).argmax())"""

HOG = """#coding:L1
from numpy import*
from scipy.ndimage import affine_transform as g
def f(X):
 A=c_[-13.5:14]
 s=.75*sum(A.T*A*X)/(1+sum(A*A*X))
 y,x=gradient(g(X*1.,[[1,0,0],[s,1,-13.5*s]],order=1))
 R=exp(-((A.T-c_[-9.5:10:3.8])/2.7)**2)
 H=R@((x+1j*y)*exp(.25j*pi*c_[:8])[:,:,None]).real.clip(0)**3@R.T
 return int(argmax(([*map(ord,DATA)]//3**c_[:5]%3).reshape(10,-1)@sqrt(H/(H.sum(0)+1e-4)).flat))"""


def literal(data):
    """Quote single-byte text without introducing physical line breaks."""
    raw = data.astype("u1").tobytes()
    quote = min([b"'", b'"'], key=raw.count)
    raw = raw.replace(b"\\", b"\\\\").replace(b"\r", b"\\r").replace(quote, b"\\" + quote)
    return quote + raw + quote


def encode_cnn(weights):
    # Base 15. The offset keeps every code away from NUL, LF and CR.
    values = np.rint(weights).astype(int).clip(-7, 7).reshape(2, 493) + 7
    packed = values[0] + 15 * values[1]
    programs = (
        CNN.replace("OFFSET", str(offset)).encode().replace(b"DATA", literal(packed + offset))
        for offset in range(14, 32)
    )
    return min(programs, key=len)


def encode_hog(weights):
    if weights.shape != (288, 10) or not np.isin(weights, (-1, 0, 1)).all():
        raise ValueError("Expected 288x10 ternary weights")
    digits = (weights.T.reshape(5, -1) + 1).astype(int)
    # Adding one to every class weight adds the same term to all scores.
    packed = (digits * 3 ** np.arange(5)[:, None]).sum(0)
    # Codes 243..255 have the same low five trits as 0..12.
    packed[packed < 13] += 243
    return HOG.encode().replace(b"DATA", literal(packed))


def save(path, program, images, labels):
    if len(program) > LIMIT:
        raise ValueError(f"{path.name} requires {len(program)} bytes, limit is {LIMIT}")
    env = {}
    exec(compile(program, str(path), "exec"), env)  # noqa: S102 - own generated source
    correct = sum(env["f"](image) == label for image, label in zip(images, labels, strict=True))
    print(
        f"{path.name} | {len(program)} B | dev {correct}/{len(labels)} = {correct / len(labels):.2%}"
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(program)
