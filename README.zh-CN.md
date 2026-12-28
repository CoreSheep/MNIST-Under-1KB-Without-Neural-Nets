# MNIST Under 1KB · 不用神经网络识别手写数字

**代码和权重共 979 字节，在 MNIST 官方测试集上达到 98.70%。** [HOG 分类器](models/mnist980_hog.py)用一个 `f(X)` 函数、NumPy 和 SciPy 完成识别。

> **No neural networks. No backpropagation. No gradient descent.**
>
> **不用神经网络，不用反向传播，不用梯度下降。**

[![三行核心计算。归一化特征、解码权重、返回得分最高的数字。](demos/media/classifier.svg)](#完整的-fx-函数)

[完整函数与权重](#完整的-fx-函数) · [979 字节原文件](models/mnist980_hog.py)

**灵感来源** · 这个项目受 Jiayi Weng 的博客原文 [《Beating Neural Nets with Code》](https://trinkle23897.github.io/beating-neural-nets/) 启发。沿着文章里直接写代码解决分类问题的思路，我们给 MNIST 加了一个限制，推理代码和学到的权重加起来要装进 1,000 字节。[原文 BibTeX](docs/references.bib)

[English](README.md) · [交互演示](demos/hog.html) · [30 秒视频](demos/media/hog.zh-CN.mp4) · [一图看懂预测](demos/media/hog.zh-CN.png) · [测试报告](results/test980.json)

![不用神经网络识别手写数字 9。先校正倾斜，再计算方向梯度、汇总 288 个特征、解码三值权重并给十个类别打分。](demos/media/hog.zh-CN.gif)

动画用 30 秒展示测试集编号 **#0007** 的手写数字「9」如何被识别。下载 [hog.html](demos/hog.html) 后用浏览器打开，可以暂停、调速、跳到任意一步，也可以切换 0 到 9 的样本和两个错例。页面内置中英文说明，可断网使用。

## 既然不用梯度下降，为什么 `f(X)` 里有 `np.gradient`？

**图像梯度衡量的是亮度随像素位置的变化。** 下面这行代码在校正后的图像中寻找笔画边缘。

```python
gy, gx = np.gradient(image)
```

设 $I(y,x)$ 是第 $y$ 行、第 $x$ 列的像素亮度。对于图像内部的像素，NumPy 分别比较上下、左右两侧的亮度。

```math
\boxed{
\begin{aligned}
G_y(y,x) &= \frac{I(y+1,x)-I(y-1,x)}{2} \\[6pt]
G_x(y,x) &= \frac{I(y,x+1)-I(y,x-1)}{2}
\end{aligned}
}
```

以动画里校正后的 **「9」** 为例。观察 `image[13, 14]`，左侧像素亮度为 0，右侧约为 248.86。水平梯度 `gx[13, 14] ≈ (248.86 − 0) / 2 ≈ 124.43`。亮度在这里陡增，说明遇到了笔画边缘。

**梯度下降用的是损失函数对模型权重的偏导数。** HOG 版训练时不需要计算这些偏导数，分两步就能学到 2,880 个权重。

1. [拟合线性分类器](mnist/train/hog.py#L39-L57)。用迭代加权岭回归，每一轮都通过 `np.linalg.solve` 直接求解线性方程组。
2. [搜索三值权重](mnist/train/hog.py#L60-L85)。每次固定其他权重，比较当前权重取 −1、0、1 时的损失。只有损失降低时才更新。

<details>
<summary>展开查看训练流程图</summary>

![从提取笔画边缘到打包 2,880 个权重，四步完成 HOG 分类器的训练。](demos/media/training.zh-CN.png)

[离线查看中英文训练流程图](demos/training.html)

</details>

仓库里的 [CNN 对照组](mnist/train/cnn.py)使用反向传播，单独训练和评测，不参与 HOG 版的训练或推理。

## 一行代码决定预测结果

按固定的图像处理规则提取 288 个特征 $h_k(X)$，无需预训练模型。用解码后的权重矩阵 $W$ 的第 $d$ 行给数字 $d$ 打分，**得分最高的数字就是预测结果。**

```math
\boxed{f(X) = \arg\max_{d \in \{0,\ldots,9\}} \sum_{k=1}^{288} W_{dk}\,h_k(X)}
```

```python
return int(np.argmax(weights @ features.ravel()))
```

在测试图 **#0007** 上，数字 **9** 得分最高，约为 **87.44**。排第二的是数字 4，得分约为 84.97。

## 完整的 `f(X)` 函数

<details>
<summary>展开可运行的 Python 代码和全部 2,880 个权重</summary>

安装 NumPy 和 SciPy 后，把下面整段代码复制到 Python 文件或 Notebook 即可运行。代码里包含全部 2,880 个权重。输入是 **28 × 28 的 NumPy uint8 数组**，黑底亮字，灰度范围 0–255。返回值是 0 到 9 的 Python 整数。

[979 字节原文件](models/mnist980_hog.py)用 Latin-1 字符保存权重，其中包含不可见字符。为了方便从 GitHub 复制，下面用 Base64 表示同一组权重，把压缩权重放在函数下方的 `packed` 里，因此展示代码更长。

```python
from base64 import b64decode

import numpy as np
from scipy.ndimage import affine_transform


def f(X):
    # 校正 75% 的水平倾斜。
    a = np.c_[-13.5:14]
    s = .75 * (a.T*a*X).sum() / (1 + (a*a*X).sum())
    matrix = [[1, 0, 0], [s, 1, -13.5*s]]
    image = affine_transform(X*1., matrix, order=1)

    # D 表示八个方向，R 将每个方向的响应汇总到 6 × 6 网格。
    gy, gx = np.gradient(image)
    D = np.exp(.25j*np.pi*np.c_[:8])[:, :, None]
    R = np.exp(-((a.T - np.c_[-9.5:10:3.8]) / 2.7)**2)
    H = R @ ((gx + 1j*gy) * D).real.clip(0)**3 @ R.T
    b = np.frombuffer(packed, "u1")

    features = np.sqrt(H / (H.sum(0) + 1e-4))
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

</details>

<details>
<summary>查看原版紧凑函数，权重中的特殊字节用转义符显示</summary>

这个代码块也能单独运行。函数体与发布版一致，只有权重字符串做了转义和分行，省去了原文件的编码声明。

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

## 快速开始

在项目根目录执行以下命令，建议使用 Python 3.12。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py --model 980-hog --index 7
```

这张图的预测结果是 **9**。首次运行会下载 MNIST 测试集并[校验文件](mnist/dataset.py)。要识别自己的图片，可以运行 `python predict.py --model 980-hog --image digit.png`。选一张纯色背景、只写一个数字的图片即可。

在项目根目录的同一个 Python 会话里，执行完上面的函数代码后，运行下面三行即可复现动画里的数字。

```python
from mnist.dataset import mnist
images, _ = mnist("test")
print(f(images[7]))  # 9
```

## 979 字节如何识别数字

Jiayi Weng 在[原文](https://trinkle23897.github.io/beating-neural-nets/)中介绍了用 Fisher 向量提取图像特征、用岭回归完成分类的 ImageNet 实验。我们先在 [MNIST 上复现这条路线](docs/experiments.zh-CN.md)，随后为了压缩体积，改用方向梯度直方图（HOG）和三值权重。

1. **校正笔迹。** 用图像二阶矩估计倾斜程度，再将各行水平移动，校正 75% 的倾斜。
2. **提取边缘。** 把水平和竖直方向的亮度变化投影到八个方向。保留正响应，取三次方后在 6 × 6 网格上做高斯加权汇总。按位置归一化后得到 8 × 6 × 6 = 288 个特征。
3. **给十个数字打分。** 将 10 × 288 的权重矩阵乘以特征向量，返回最高分对应的数字。

五个三值权重只有 3⁵ = 243 种组合，一个字节就能存下。程序直接使用解码后的 0、1、2，等价于给十类分数加上同一个常数，最大值的位置不变。

| [mnist980_hog.py](models/mnist980_hog.py) 的组成 | 字节数 |
|---|---:|
| 编码声明、导入、函数定义、图像处理、解码和打分 | 394 |
| 2,880 个压缩权重 | 576 |
| 权重字符串中的额外转义字符 | 9 |
| **未压缩文件总计** | **979** |

Python 解释器、已安装的库、训练工具和演示文件另计。推理函数不访问外部权重、数据文件或网络。复制时请保留 **Latin-1** 原始编码。查看逻辑可以打开[可读的源码模板](mnist/train/export.py)。

## 无神经网络版的核验与重训

```bash
wc -c models/mnist980_hog.py
python -m mnist.verify --hog-only
python -m mnist.train.hog
cmp models/retrained980_hog.py models/mnist980_hog.py
```

[核验脚本](mnist/verify.py)将程序复制到空目录，隔离子进程只接收像素，逐张调用 `f(X)`，主进程用 10,000 张官方测试图的标签计算准确率。训练时用 55,000 张图拟合，另取 5,000 张选型。本机在没有安装 PyTorch 的环境中从头重训，得到了逐字节一致的文件。

## 对照实验

| 独立分类器 | 使用神经网络 | 文件大小 | 正确张数 / 10,000 | 准确率 |
|---|:---:|---:|---:|---:|
| **[方向梯度直方图](models/mnist980_hog.py)** | **否** | **979 B** | **9,870** | **98.70%** |
| [频谱版](models/mnist154.py) | 否 | 154 B | 9,257 | 92.57% |
| [共享卷积核 CNN](models/mnist980.py) | 是 | 978 B | 9,916 | 99.16% |

HOG 版错了 130 张，其中有 35 张是数字 9。CNN 版错了 84 张，两版有 34 张共同错例。可在本地打开[错例筛选页面](demos/errors.html)，也可以下载[逐张预测](results/predictions980.csv)。

<details>
<summary>可选的神经网络对照组 · 978 字节，99.16%</summary>

[交互演示](demos/cnn.html)、[视频](demos/media/cnn.zh-CN.mp4)和[流程图](demos/media/cnn.zh-CN.png)展示独立的 CNN 对照组。模型将一组卷积核复用四次，汇总 25 个平移视图的特征。文件由 485 字节代码和 493 字节权重组成。

![CNN 对照组以数字 7 为例，展示 25 个平移视图、共享卷积核、池化和打分。](demos/media/cnn.zh-CN.gif)

[卷积训练器](mnist/train/cnn.py)使用 [Joe Philleo 的 Philleo-993](https://github.com/jphilleo/mnist-golf-1000/tree/b0f1844cb754f9d545d58212ddb498da7beac420) 初始化和蒸馏。公开教师权重可能已见过开发图，首页分数均来自官方测试集。完整重训可能出现参数差异。本机从保留的量化检查点重做最后一层，得到逐字节一致的文件。

```bash
python -m pip install -r requirements-980.txt
python -m mnist.verify
python -m mnist.experiments.verify154
python -m unittest -v
```

详见[训练命令、选型和复核记录](docs/training.zh-CN.md)。

</details>

<details>
<summary>重新生成流程图和动画</summary>

[记录脚本](mnist/demos/hog.py)读取原函数实际计算的梯度、归一化特征和类别分数。校正过程中的中间画面用来演示一次仿射变换。柱状图每次累加六个特征，最后一帧显示原程序传给 `argmax` 的十个分数。

```bash
python -m mnist.demos.code  # 从 README 生成函数高亮图
python -m mnist.demos.hog
# 另行导出 GIF 和 MP4 需要支持 libx264 的 FFmpeg
python -m pip install playwright==1.66.1
python -m playwright install chromium
python -m mnist.demos.render --model hog
# 可选的 CNN 版需要安装 requirements-980.txt
python -m mnist.demos.render --model cnn
```

每次渲染都会导出中英文两套文件，包括 1600 × 900 的预测流程图、30 秒的 MP4 和循环播放的 GIF。HOG 版还会导出[训练流程图](demos/training.html)。

[HOG 动画](mnist/demos/web/hog.js)和 [CNN 动画](mnist/demos/web/cnn.js)共用一个[离线播放器](mnist/demos/web/player.js)。

</details>

## 项目结构

| 目录 | 内容 |
|---|---|
| [models/](models/) | 可直接调用的 [979 字节分类器](models/mnist980_hog.py)、对照模型和训练检查点 |
| [mnist/](mnist/) | 数据加载、[训练](mnist/train/)、[核验](mnist/verify.py)、[早期实验](mnist/experiments/)和[演示生成工具](mnist/demos/) |
| [results/](results/) | 准确率、混淆矩阵与逐张预测 |
| [demos/](demos/) | 离线 HTML 演示、中英文流程图、动图和视频 |
| [docs/](docs/) | 实验记录、参考文献与第三方授权 |
| [tests/](tests/) | 模型、字节预算和动画回归测试 |

## 致谢

感谢 Jiayi Weng 于 2026 年 12 月 24 日发表的 [《Beating Neural Nets with Code》](https://trinkle23897.github.io/beating-neural-nets/) 带来的启发。[早期实验](docs/experiments.zh-CN.md)还参考了 [Revo3 heuristic learning](https://github.com/DavidLXu/revo3-heuristic-learning)（[授权声明](docs/licenses/REVO-LICENSE)）。CNN 对照组改编自 Joe Philleo 的 [Philleo-993](https://github.com/jphilleo/mnist-golf-1000)，见 [MIT 授权声明](docs/licenses/PHILLEO-LICENSE)。样本来自 Yann LeCun、Corinna Cortes 和 Christopher Burges 的 [MNIST](https://github.com/cvdfoundation/mnist)。
