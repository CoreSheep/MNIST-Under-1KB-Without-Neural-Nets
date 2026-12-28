# 在 980 字节内识别 MNIST

下列命令均从仓库根目录运行。

[中文版首页](../README.zh-CN.md)　·　[无神经网络版动画](../demos/media/hog.zh-CN.gif)　·　[CNN 动画](../demos/media/cnn.zh-CN.gif)　·　[卷积版](../models/mnist980.py)　·　[梯度直方图版](../models/mnist980_hog.py)　·　[错例筛选](../demos/errors.html)　·　[逐张预测](../results/predictions980.csv)　·　[测试报告](../results/test980.json)

本实验受 Jiayi Weng 的 [《Beating Neural Nets with Code》](https://trinkle23897.github.io/beating-neural-nets/) 启发。**无神经网络的 HOG 版达到 98.70%，CNN 对照组达到 99.16%。** 达到 99.90% 需要在 10,000 张图中认对 9,990 张，卷积版还差 74 张。若要求严格超过 99.90%，还差 75 张。

| 独立文件 | 代码 | 文件内的权重 | 总计 | 正确 | 错误 | 准确率 |
|---|---:|---:|---:|---:|---:|---:|
| [共享卷积核 CNN](../models/mnist980.py) | 485 B | 493 B | **978 B** | 9,916 | 84 | **99.16%** |
| [梯度直方图 HOG](../models/mnist980_hog.py) | 394 B | 585 B | **979 B** | 9,870 | 130 | **98.70%** |
| [之前的频谱版](../models/mnist154.py) | 106 B | 48 B | 154 B | 9,257 | 743 | 92.57% |

两个新程序互相独立，任选一个文件即可运行。大小取未压缩的 Python 源文件的实际字节数。导入、编码声明、函数定义、预处理、解码、所有推理参数和类别选择均已计入。字符串两端的引号计入代码，权重所需的转义符计入权重。与之前一致，解释器、通用库、训练和评测工具不计入推理文件大小。两个函数均不读取外部文件、网络、标签或其他样本。

## 直接调用

无神经网络版使用 `from models.mnist980_hog import f`，安装 `requirements.txt` 后可用 `python -m mnist.verify --hog-only` 独立核验。下面同时说明 CNN 对照组的用法。

从项目目录执行。使用 Python 3.12，输入是单张 28×28 的 NumPy uint8 灰度图，黑底亮字，取值 0 到 255。返回值是 0 到 9 的 Python int。

```python
from models.mnist980 import f
from mnist.dataset import mnist

images, labels = mnist("test")
print(f(images[0]))  # 7
```

只需要无神经网络版时改用 `from models.mnist980_hog import f`。卷积版用 PyTorch，HOG 版用 NumPy 和 SciPy。两份文件都使用 Latin-1 单字节编码。复制时保留原始字节，避免编辑器自动转成 UTF-8、替换换行或格式化。可读的源代码模板见 [export.py](../mnist/train/export.py)。

```bash
# 全新解压时可先运行 uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements-980.txt
wc -c models/mnist980.py models/mnist980_hog.py
python predict.py --model 980 --index 95
python predict.py --model 980-hog --index 95
python -m mnist.verify
python -m unittest -v
python -m mnist.demos.errors
```

也可以用 `--image digit.png` 替代 `--index 95`。命令行工具会先把用户图片转换为 MNIST 格式。测试时直接使用原始 IDX 像素，完全跳过图片文件的裁剪和居中。

[verify.py](../mnist/verify.py) 用 [dataset.py](../mnist/dataset.py) 核对官方 IDX 下载文件的 SHA-256 和文件头。它把每个候选单独复制到空目录，启动 `python -I -B`，仅通过标准输入传入原始像素，逐张调用 `f(X)`。PyTorch 设为一个 CPU 线程。主进程核对返回值、计算准确率并生成 JSON 和 CSV。JSON 含源文件 SHA-256 和混淆矩阵，矩阵的行是真实标签，列是预测。页面只用保存的预测和图像展示错误。

## 哪些数字最难认

卷积版比频谱版净多答对 **659 张**，纠正 691 张，新增 32 个错误。它对真实标签 7 和 9 各错了 19 和 16 张，合计占 84 个错误的 41.7%。最常见的单向混淆是把 7 判作 1，共 9 张。

HOG 版在卷积版出错的 84 张中答对了 50 张。两版共同答错 34 张，其中 25 张甚至给出相同的错误答案。即使事后总能在两者中选中正确答案，也最多答对 9,966 张。这是对现有两列预测的事后分析，不能作为实际分类器成绩。要达到目标还需解决其中至少 24 张共错样本。

## 训练和选型

使用随机种子 42 打乱官方 60,000 张训练图，55,000 张拟合，5,000 张用于本轮选型。官方测试集只用于评测这两份定稿程序。卷积版借用了公开权重，原作者的训练数据可能覆盖本地 5,000 张开发图，因此开发成绩仅作调试参考。

| 开发阶段 | 正确 / 5,000 | 准确率 |
|---|---:|---:|
| 卷积量化训练后，3×3 个平移视图 | 4,958 | 99.16% |
| 同一组权重，5×5 个平移视图 | 4,964 | 99.28% |
| 同一组权重，7×7 个平移视图 | 4,958 | 99.16% |
| 5×5 个视图，再优化整数输出层 | 4,965 | 99.30% |
| 调整卷积及输出偏置的尺度，逐张运行独立程序 | 4,966 | 99.32% |
| HOG 版完成两轮三值坐标搜索，逐张运行独立程序 | 4,938 | 98.76% |

**卷积版。** 参考 Joe Philleo 的 [Philleo-993 固定版本](https://github.com/jphilleo/mnist-golf-1000/tree/b0f1844cb754f9d545d58212ddb498da7beac420)，授权见 [PHILLEO-LICENSE](licenses/PHILLEO-LICENSE)。[cnn.py](../mnist/train/cnn.py) 使用该版本 [model.py](https://github.com/jphilleo/mnist-golf-1000/blob/b0f1844cb754f9d545d58212ddb498da7beac420/model/model.py) 的常量 P 作为初始化和教师来源，放在 `models/checkpoints/philleo993.bin`。对原参数重新缩放，用软目标和真实标签做 32 轮量化感知训练，逐渐加强舍入和整数约束。训练时使用神经网络及梯度下降。最后在训练集的平移平均特征上，对输出层做一轮离散坐标搜索，并用开发集将共享卷积核的除数从 72 调到 73，偏置乘数从 16 调到 15。

986 个整数参数限制在 −7 到 7，每两个用一个十五进制组合码保存，共 493 字节。输入补零后一次提取横纵偏移各为 −2 到 2 的 25 个视图。先做一次 8 通道卷积，再把两个低秩因子相乘得到共享的 3×3 卷积核。残差卷积重复四次，每两次做最大池化。最终把每个视图的 48 个特征取平均，计算十个类别分数。多视图会增加计算量，无需额外参数。

**无神经网络版。** [hog.py](../mnist/train/hog.py) 从本地训练集拟合。二阶矩估计倾斜程度，做 75% 水平校正，然后计算 8 个方向的正梯度响应，取三次方后进行 6×6 高斯加权池化和归一化。用迭代加权岭回归得到初值，把系数量化为 −1、0、1，在训练集上通过两轮逐坐标枚举最小化平方合页损失。2,880 个三值权重每五个压到一字节。576 字节加上 9 个转义字节共占 585 字节。训练和推理均不需要神经网络。

## 重训与复核

在 Apple Silicon、Python 3.12.13、PyTorch 2.16.0、MLX 0.33.0、NumPy 2.5.5、SciPy 1.18.1 下测试。核验和推理不需要 MLX。以下命令使用独立输出名，保留定稿文件。

```bash
python -m mnist.train.hog
cmp models/retrained980_hog.py models/mnist980_hog.py

# 只有以下卷积训练步骤需要 MLX
uv pip install mlx==0.33.0
python -m mnist.train.cnn --resume-qat
cmp models/retrained980.py models/mnist980.py

# 从公开教师权重开始，重新进行量化训练
python -m mnist.train.cnn --out models/new_run980.py
```

完整重跑卷积训练时，即使固定种子也观察到参数差异。项目保留了定稿前第 32 轮的量化检查点 `models/checkpoints/qat.bin`。本机用 `--resume-qat` 从该点重新计算 55,000 张训练图的特征并优化输出层，得到逐字节一致的卷积程序。HOG 版从头重训得到逐字节一致的程序。两个训练用二进制文件都只被训练脚本读取。
