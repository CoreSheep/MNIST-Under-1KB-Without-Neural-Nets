# MNIST Under 1KB Without Neural Nets

**98.70% on MNIST in 979 bytes of Python, including the weights.** The [HOG classifier](models/mnist980_hog.py) uses a single `f(X)` function, NumPy and SciPy.

> **No neural networks. No backpropagation. No gradient descent.**

[![Python source of f(X). Compute edge responses, pool 288 features, unpack the weights and return the highest-scoring digit.](demos/media/classifier.svg)](#the-complete-fx)

[Copy the function and weights](#the-complete-fx) · [View the original 979-byte file](models/mnist980_hog.py)

**Inspiration** · Jiayi Weng’s [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/) (2026) asks “why not just write code to solve the problem?” This project tries that idea on MNIST with one extra constraint. The code **and** learned weights have to fit in 1,000 bytes. [BibTeX](docs/references.bib)

[简体中文](README.zh-CN.md) · [Interactive replay](demos/hog.html) · [30-second video](demos/media/hog.mp4) · [One-page overview](demos/media/hog.png) · [Test report](results/test980.json)

![Without neural nets, the classifier straightens a handwritten nine, extracts directional gradients, pools 288 features, unpacks ternary weights and selects the highest score.](demos/media/hog.gif)

The animation follows test image **#0007**. Download [hog.html](demos/hog.html) and open it locally to pause, scrub, switch digits or inspect two mistakes. The offline replay includes English and Chinese captions.

## Why does `f(X)` call `np.gradient`?

**Image gradients measure how brightness changes across pixels.** This line finds the edges of the strokes in the straightened image.

```python
gy, gx = np.gradient(image)
```

For an interior pixel in row $y$ and column $x$, NumPy compares the brightness $I$ of opposite neighbors.

```math
\boxed{
\begin{aligned}
G_y(y,x) &= \frac{I(y+1,x)-I(y-1,x)}{2} \\[6pt]
G_x(y,x) &= \frac{I(y,x+1)-I(y,x-1)}{2}
\end{aligned}
}
```

In the animation's straightened **9**, look at `image[13, 14]`. The pixel to the left has brightness 0 and the one to the right about 248.86. That gives `gx[13, 14] ≈ (248.86 − 0) / 2 ≈ 124.43`, a sharp increase at the stroke's edge.

**Gradient descent uses derivatives of the loss with respect to the model weights.** The HOG trainer learns its 2,880 weights without computing those derivatives.

1. [Fit the linear classifier](mnist/train/hog.py#L39-L57). Each round of reweighted ridge regression solves a linear system with `np.linalg.solve`.
2. [Choose ternary weights](mnist/train/hog.py#L60-L85). For each weight, try −1, 0 and 1 while holding the others fixed. Keep a change only if it reduces the loss.

<details>
<summary>See the four training steps in one diagram</summary>

![Training the HOG classifier from stroke edges to 2,880 packed weights.](demos/media/training.png)

[Open the bilingual training diagram offline](demos/training.html)

</details>

The [CNN baseline](mnist/train/cnn.py) uses backpropagation in a separate experiment and plays no role in training or running the HOG model.

## The prediction in one line

Fixed image-processing rules extract 288 features $h_k(X)$ without a pretrained model. Each digit $d$ gets one score from its row of decoded weights $W$. **The highest score wins.**

```math
\boxed{f(X) = \arg\max_{d \in \{0,\ldots,9\}} \sum_{k=1}^{288} W_{dk}\,h_k(X)}
```

```python
return int(np.argmax(weights @ features.ravel()))
```

For image **#0007**, the highest score is **87.44** for digit **9**. The runner-up is 4 with 84.97.

## The complete `f(X)`

Copy this whole block into a Python file or notebook with NumPy and SciPy installed. It includes all 2,880 weights. Pass a **28 × 28 NumPy uint8 array** with bright strokes on a dark background (0–255). The result is a Python `int` from 0 to 9.

The [979-byte file](models/mnist980_hog.py) stores its weights as raw Latin-1 characters. This version puts the bytes in `packed` below the function and uses Base64 so they survive copying from GitHub. The extra formatting and Base64 make this snippet longer.

```python
from base64 import b64decode

import numpy as np
from scipy.ndimage import affine_transform


def f(X):
    # Correct 75% of the horizontal slant.
    a = np.c_[-13.5:14]
    s = .75 * (a.T*a*X).sum() / (1 + (a*a*X).sum())
    matrix = [[1, 0, 0], [s, 1, -13.5*s]]
    image = affine_transform(X*1., matrix, order=1)

    # D selects eight directions. R pools each response on a 6 × 6 grid.
    gy, gx = np.gradient(image)
    D = np.exp(.25j*np.pi*np.c_[:8])[:, :, None]
    R = np.exp(-((a.T - np.c_[-9.5:10:3.8]) / 2.7)**2)
    H = R @ ((gx + 1j*gy) * D).real.clip(0)**3 @ R.T
    features = np.sqrt(H / (H.sum(0) + 1e-4))

    # Unpack five base-3 digits per byte and score all ten classes.
    b = np.frombuffer(packed, "u1")
    weights = (b // 3**np.c_[:5] % 3).reshape(10, 288)
    return int(np.argmax(weights @ features.ravel()))


packed = b64decode(
    "Qyhn1JAWPQ9qhbndH17H1rvlH3c/UJfcKG/fepvJImpjZrf/MnftVYq8KmF7cZHl"
    "wKWwWjqXeW21gGT4fHBxlHx9fMqvEEYqihD6eZR9DVZev8qDeBCdx3DTWrczlM9/"
    "fxND4VsxeXxhwnYlJ5R5P4BDKHmCypCBc3PDccleIna+yph2+aOvl0Z5QhAZepRG"
    "PER3fMqCZdDu4s1nwrgyyNZ2j9PmKcl5qMN67nUlo3iUJ38oJy4WenlDPXqsp2eL"
    "V6bcwCvQX5KUzdjQnZQo28F5EFyAMeR4MoJfX4J6eXrB2+XTeXN8ltvH9m95TXh7"
    "oB9/zysrEaXKxEUnQzFfcXl5LCh6rJRpwXxN2K4ZdtPcyNVVea/BPnomKF38ecd2"
    "QykyL+tdlIJkb1dYfWrqPx8ioUaPfjE9nkttq4tfgjGaypwpKBdZ1//SKXzKmnlQ"
    "KYK9xdN3et+pWWLJx8pmcGxtg2EodraJccHJ66+vInTbmbQNT4LGyoF3TzGuYEJ2"
    "O/G3k0ORdp1eDZWRiLaCeUPTHiN4+pcofX2Uyo5zRJVulHAsl3lbxnl5hYJnXm6R"
    "h6l9Ll55xatdpnJ5uV6QwKPK5EVCv8iU/SfGdnyU23aUl5SROjEUfFh5fYyK5V55"
    "NNAkKIKq5ul4DU5waJ7UEBB51F5ewsuCY4Jkpl1eXiqN4UJ5RkV1q0V8Rn3/VHZT"
    "oNOTkxM4mIJg/16RennTg4B6eXnFWILQyF5gWcJucR/Bc17ck15WXlWccNPvgnx2"
)
```

<details>
<summary>See the original compact function with escaped weight bytes</summary>

The function body matches the shipped code. Only the string literal is escaped and wrapped for display. Copy this block on its own to run it.

```python
from numpy import*
from scipy.ndimage import affine_transform as g
def f(X):
 A=c_[-13.5:14]
 s=.75*sum(A.T*A*X)/(1+sum(A*A*X))
 y,x=gradient(g(X*1.,[[1,0,0],[s,1,-13.5*s]],order=1))
 R=exp(-((A.T-c_[-9.5:10:3.8])/2.7)**2)
 H=R@((x+1j*y)*exp(.25j*pi*c_[:8])[:,:,None]).real.clip(0)**3@R.T
 return int(argmax(([*map(ord,
    "C(g\xd4\x90\x16=\x0fj\x85\xb9\xdd\x1f^\xc7\xd6\xbb\xe5\x1fw?P\x97\xdc("
    "o\xdfz\x9b\xc9\x22jcf\xb7\xff2w\xedU\x8a\xbc*a{q\x91\xe5\xc0\xa5\xb0Z:"
    "\x97ym\xb5\x80d\xf8|pq\x94|}|\xca\xaf\x10F*\x8a\x10\xfay\x94}\x0dV^"
    "\xbf\xca\x83x\x10\x9d\xc7p\xd3Z\xb73\x94\xcf\x7f\x7f\x13C\xe1[1y|a\xc2"
    "v%'\x94y?\x80C(y\x82\xca\x90\x81ss\xc3q\xc9^\x22v\xbe\xca\x98v\xf9\xa3"
    "\xaf\x97FyB\x10\x19z\x94F<Dw|\xca\x82e\xd0\xee\xe2\xcdg\xc2\xb82\xc8"
    "\xd6v\x8f\xd3\xe6)\xc9y\xa8\xc3z\xeeu%\xa3x\x94'\x7f('.\x16zyC=z\xac"
    "\xa7g\x8bW\xa6\xdc\xc0+\xd0_\x92\x94\xcd\xd8\xd0\x9d\x94(\xdb\xc1y\x10"
    "\x5c\x801\xe4x2\x82__\x82zyz\xc1\xdb\xe5\xd3ys|\x96\xdb\xc7\xf6oyMx{"
    "\xa0\x1f\x7f\xcf++\x11\xa5\xca\xc4E'C1_qyy,(z\xac\x94i\xc1|M\xd8\xae"
    "\x19v\xd3\xdc\xc8\xd5Uy\xaf\xc1>z&(]\xfcy\xc7vC)2/\xeb]\x94\x82doWX}j"
    "\xea?\x1f\x22\xa1F\x8f~1=\x9eKm\xab\x8b_\x821\x9a\xca\x9c)(\x17Y\xd7"
    "\xff\xd2)|\xca\x9ayP)\x82\xbd\xc5\xd3wz\xdf\xa9Yb\xc9\xc7\xcafplm\x83a"
    "(v\xb6\x89q\xc1\xc9\xeb\xaf\xaf\x22t\xdb\x99\xb4\x0dO\x82\xc6\xca\x81w"
    "O1\xae`Bv;\xf1\xb7\x93C\x91v\x9d^\x0d\x95\x91\x88\xb6\x82yC\xd3\x1e#x"
    "\xfa\x97(}}\x94\xca\x8esD\x95n\x94p,\x97y[\xc6yy\x85\x82g^n\x91\x87"
    "\xa9}.^y\xc5\xab]\xa6ry\xb9^\x90\xc0\xa3\xca\xe4EB\xbf\xc8\x94\xfd'"
    "\xc6v|\x94\xdbv\x94\x97\x94\x91:1\x14|Xy}\x8c\x8a\xe5^y4\xd0$(\x82\xaa"
    "\xe6\xe9x\x0dNph\x9e\xd4\x10\x10y\xd4^^\xc2\xcb\x82c\x82d\xa6]^^*\x8d"
    "\xe1ByFEu\xabE|F}\xffTvS\xa0\xd3\x93\x93\x138\x98\x82`\xff^\x91zy\xd3"
    "\x83\x80zyy\xc5X\x82\xd0\xc8^`Y\xc2nq\x1f\xc1s^\xdc\x93^V^U\x9cp\xd3"
    "\xef\x82|v"
 )]//3**c_[:5]%3).reshape(10,-1)@sqrt(H/(H.sum(0)+1e-4)).flat))
```

</details>

## Try it

Run these commands from the repository root with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --model 980-hog --index 7
```

The example returns **9**. The first run downloads the official MNIST test split and [verifies its checksums](mnist/dataset.py). For a single digit on a plain background, use `python predict.py --model 980-hog --image digit.png`.

To run the example from the animation, execute this after the function above in the same Python session from the repository root.

```python
from mnist.dataset import mnist
images, _ = mnist("test")
print(f(images[7]))  # 9
```

## How it works

Weng’s [ImageNet experiment](https://trinkle23897.github.io/beating-neural-nets/) paired Fisher vectors with ridge regression. Our [earlier MNIST experiment](docs/experiments.zh-CN.md) followed that approach. To fit the byte budget, the current classifier uses a compact histogram of oriented gradients (HOG) and three possible values for each learned weight.

1. **Straighten the digit.** Estimate horizontal slant from image moments and correct 75% of it with a shear.
2. **Measure edges.** Project the horizontal and vertical intensity differences onto eight directions. Cube positive responses and pool them with Gaussian weights on a 6 × 6 grid. Normalize across directions to get 8 × 6 × 6 = 288 features.
3. **Score ten classes.** Multiply the 10 × 288 weight matrix by the feature vector. The index of the largest score is the predicted digit.

Five ternary weights have only 3⁵ = 243 combinations. One byte holds all five. The program decodes the weights as 0, 1 and 2, adding the same constant to every class score and preserving the winner.

| Inside [mnist980_hog.py](models/mnist980_hog.py) | Bytes |
|---|---:|
| Encoding declaration, imports, `f(X)`, transforms, decoding and scoring | 394 |
| 2,880 packed weights | 576 |
| Extra escape characters in the string literal | 9 |
| **Raw Python file** | **979** |

The size is measured before compression. Python, installed libraries, training tools and visualizations are outside the file. The function reads no external weights, data files or network resources. Preserve the **Latin-1** bytes when moving the file. The [source template](mnist/train/export.py) shows the code without the packed string.

## Verify and retrain without neural nets

```bash
wc -c models/mnist980_hog.py
python -m mnist.verify --hog-only
python -m mnist.train.hog
cmp models/retrained980_hog.py models/mnist980_hog.py
```

The [verifier](mnist/verify.py) copies the program into an empty directory. An isolated Python process receives just the pixels. The parent compares all 10,000 predictions with the official test labels. Training used 55,000 images with 5,000 reserved for model selection. Retraining reproduced the shipped bytes on the development machine.

## Comparison

| Standalone classifier | Neural network | Size | Correct / 10,000 | Accuracy |
|---|:---:|---:|---:|---:|
| **[Gradient histograms](models/mnist980_hog.py)** | **No** | **979 B** | **9,870** | **98.70%** |
| [Spectral classifier](models/mnist154.py) | No | 154 B | 9,257 | 92.57% |
| [Shared-kernel CNN](models/mnist980.py) | Yes | 978 B | 9,916 | 99.16% |

The HOG classifier missed 130 images, including 35 nines. The CNN missed 84 images. Both missed 34 of the same images. Explore the [error gallery](demos/errors.html) locally or inspect the [per-image predictions](results/predictions980.csv).

<details>
<summary>Optional neural network baseline · 99.16% in 978 bytes</summary>

The [CNN replay](demos/cnn.html), [video](demos/media/cnn.mp4) and [overview](demos/media/cnn.png) show the separate PyTorch model. It reuses one convolution kernel for four residual steps and averages features over 25 translated views. The file contains 485 bytes of code and 493 bytes of weights.

![The CNN baseline processes a seven through 25 views, repeated convolutions and ten scores.](demos/media/cnn.gif)

The [CNN trainer](mnist/train/cnn.py) uses [Joe Philleo’s Philleo-993](https://github.com/jphilleo/mnist-golf-1000/tree/b0f1844cb754f9d545d58212ddb498da7beac420) for initialization and distillation. The public teacher may have seen the development images. All headline scores use the official test split. Full training can vary. Resuming the included quantized checkpoint reproduced the shipped file on the development machine.

```bash
python -m pip install -r requirements-980.txt
python -m mnist.verify
python -m mnist.experiments.verify154
python -m unittest -v

# Optional CNN training on Apple silicon
python -m pip install mlx==0.33.0
python -m mnist.train.cnn --resume-qat
cmp models/retrained980.py models/mnist980.py
```

See the [training notes in Chinese](docs/training.zh-CN.md) for additional results.

</details>

<details>
<summary>Regenerate the diagrams and animations</summary>

[hog.py](mnist/demos/hog.py) records the gradients, normalized features and scores from the shipped function. Intermediate shears illustrate the single affine transform. The score animation expands the matrix product six terms at a time. Final scores are the original inputs to `argmax`.

```bash
python -m mnist.demos.code  # Highlight the function from this README
python -m mnist.demos.hog
# GIF and MP4 export requires FFmpeg with libx264 on PATH
python -m pip install playwright==1.66.1
python -m playwright install chromium
python -m mnist.demos.render --model hog
# Optional CNN replay requires requirements-980.txt
python -m mnist.demos.render --model cnn
```

Each render exports a 1600 × 900 overview, a 30-second MP4 and a looping GIF in English and Chinese. The HOG render also captures the [training diagram](demos/training.html).

The [HOG scenes](mnist/demos/web/hog.js) and [CNN scenes](mnist/demos/web/cnn.js) share an [offline player](mnist/demos/web/player.js).

</details>

## Repository layout

| Directory | Contents |
|---|---|
| [models/](models/) | The [979-byte classifier](models/mnist980_hog.py), baselines and training checkpoints |
| [mnist/](mnist/) | Data loading, [training](mnist/train/), [verification](mnist/verify.py), [experiments](mnist/experiments/) and [demo builders](mnist/demos/) |
| [results/](results/) | Accuracy reports, confusion matrices and predictions for each image |
| [demos/](demos/) | Offline HTML demos, PNG diagrams, GIFs and videos |
| [docs/](docs/) | Experiment notes, references and third-party notices |
| [tests/](tests/) | Model, byte-budget and animation regression tests |

## Credits

The original inspiration was Jiayi Weng, [*Beating Neural Nets with Code*](https://trinkle23897.github.io/beating-neural-nets/), December 24, 2026. The [earlier experiments](docs/experiments.zh-CN.md) also drew on [Revo3 heuristic learning](https://github.com/DavidLXu/revo3-heuristic-learning) ([notice](docs/licenses/REVO-LICENSE)). The CNN adapts [Philleo-993](https://github.com/jphilleo/mnist-golf-1000) by Joe Philleo ([MIT notice](docs/licenses/PHILLEO-LICENSE)). Images come from [MNIST](https://github.com/cvdfoundation/mnist) by Yann LeCun, Corinna Cortes and Christopher Burges.
