# 早期实验记录 · 从 Revo3 到 154 字节

下列命令均从仓库根目录运行。

[返回项目首页](../README.zh-CN.md)　·　[978 字节版本](training.zh-CN.md)

[打开离线手写演示](../demos/handwriting.html)　·　[测试报告](../results/test.json)　·　[逐张预测](../results/predictions.csv)　·　[验证实验](../results/dev.json)

**[新版 154 字节分类器](../models/mnist154.py) 在 MNIST 官方测试集上达到 92.57%。** 原版为 76.88%，新版用同样的字节数多认对 1,569 张。文件自带 NumPy 导入、函数定义、特征提取和全部权重。传入一张 28×28 的 uint8 灰度图，调用 `f(X)` 即可返回数字。

项目也保留了 [Revo3 的单字节权重编码](https://github.com/DavidLXu/revo3-heuristic-learning/tree/02a6f6889383f280f6ab8ff1b3fbbaef496f2983) 与 [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/) 中 Fisher 向量和岭回归的组合实验。原五个模型都在 CPU 上训练，无神经网络、预训练特征或梯度下降。

## 原五个模型的实测结果

[MNIST](https://github.com/cvdfoundation/mnist) 官方训练集有 60,000 张。频谱版使用其中 55,000 张搜索权重，5,000 张用于选型，其他四个模型最终在全部训练集上拟合。以下分数使用导出的文件和官方测试集的 10,000 张原图，顺序与原始 IDX 文件一致。

| 分类器 | 正确张数 | 准确率 | 文件大小 | 大小包含的内容 |
|---|---:|---:|---:|---|
| [频谱版 154](../models/mnist154.py) | 9,257 | **92.57%** | 154 B | 106 B 推理代码与 48 B 参数 |
| [原版 154](../models/mnist154_v1.py) | 7,688 | 76.88% | 154 B | 114 B 推理代码与 40 B 参数 |
| [Fisher 压缩版](../models/packed.npz) | 9,928 | **99.28%** | 54,216 B | PCA、GMM、字节编码、缩放、偏置及 NPZ 容器 |
| [Fisher 完整版](../models/fisher.npz) | 9,926 | 99.26% | 279,206 B | PCA、GMM、浮点权重、偏置及 NPZ 容器 |
| [极简 103](../models/mnist103.py) | 4,815 | 48.15% | 103 B | Python 源码、导入、权重 |

两个 NPZ 文件都需要外部推理代码。五项都没有计入 Python 解释器和已安装的依赖。网页同时内嵌五个模型、20 张示例以及界面代码，网页大小另计。

比较两个 154 字节版本，新版纠正了 1,819 个旧错误，也引入了 250 个新错误，另有 493 张两者都认错。错误总数从 2,312 降到 743。新版最常见的错误是把 9 认成 7，共 43 次。每张图上的两个预测都在 [predictions.csv](../results/predictions.csv) 的 `tiny154` 和 `tiny154_v1` 列中。

比较两个 Fisher 版本，压缩后文件减少 **80.58%**。两版的预测仅在 22 张图上不同，压缩后原有的 12 个错误变对，又增加 10 个错误。相差 0.02 个百分点，单次结果不足以证明压缩提升了准确率。压缩版的 72 个错误中，有 20 个来自数字 9。最常见的单向错误是把 4 认成 9，共 7 次。混淆矩阵按真实标签分行、预测标签分列。

博客报告的 93.61% 是 Fashion-MNIST 服饰分类。本项目使用数字 MNIST，无法直接比较两个数字。原五个模型的实验没有 CNN 对照组。

## 直接试用

用现代浏览器打开 [handwriting.html](../demos/handwriting.html)，可断网使用。直接在画布上写一个 0–9 数字，松手就会更新五个预测。下方可以切换到频谱版认错的前十张图。柱状图将频谱版的代价取负并缩放，最高柱为预测类别。网页手写输入会缩放到 20×20 范围内并按重心居中，测试集样本保持原始像素。手写板上的表现取决于笔迹与 MNIST 的差异。

安装依赖后可在本目录运行命令行版本，首次执行会下载数据。

```bash
source .venv/bin/activate
python -m mnist.experiments.verify154
python predict.py --index 1
python predict.py --index 247
python -m mnist.experiments.evaluate
python -m unittest -v
```

样本 1 的标签是 2，原版判成 5，频谱版判对。样本 247 的标签是 4，五版都认成了 6。识别自己的图片可运行 `python predict.py --image digit.png`，支持纯色背景上的单个深色或浅色数字。这里的简单裁切不适合整页文字或复杂背景。

只试极简版时只需 NumPy。输入用 **28×28 的 uint8 灰度数组，黑底亮字**。下例使用数据加载器读取一张原图，推理函数本身不读取数据集或权重文件。

```python
from mnist.dataset import mnist
from models.mnist154 import f

images, labels = mnist("test")
print(f(images[0]))  # 7
```

三个小程序都使用 64 位 NumPy 的整数幂溢出语义。原版 154 还依赖 uint8 求和后的类型提升。不要自动格式化或添加末尾换行。频谱版的字节串在 `#D` 和 `fOF` 之间有一个空格，它也是权重。

## 154 字节是怎么分配的

[查看源文件](../models/mnist154.py)　·　[训练脚本](../mnist/experiments/train154.py)　·　[退火搜索](../mnist/experiments/anneal.cpp)　·　[各阶段记录](../results/dev154.json)

1. 原版裁掉左右两侧，只保留中央 16 列，再按块平均。新版直接读取所有像素。使用 NumPy 的 `gradient` 嵌套两次，与原图相乘，得到形状为 3×2×28×28 的六张响应图。第二次运算包含沿两个一阶导数通道的差分。
2. `fft.irfftn` 在四个轴上做逆实数傅里叶变换。转置后截取左上角的 3×3 个空间位置。每个位置有六个值，跳过前六个空间直流分量，保留 48 个值。如此既保留空间分布信息，也有空间把 `f(X)` 函数定义写进文件。
3. 每个特征用一个 ASCII 字符编码。令字符的字节值为 b，按 int64 溢出规则计算 b 的 11 至 20 次幂。48 个字符生成 10×48 的打分矩阵。矩阵乘上特征向量，代价最低的类别获胜。

特征与编码思路参考了 [Miles Cranmer 的 154 字节实验复现](https://github.com/CodeWithBehnam/mnist-154-mlx)、[Solstice Emporium 的 3×3 切片与后续实验](https://github.com/ajanraj/mnist) 和[离散退火搜索的公开说明](https://github.com/arkeshbora1-hue/mnist-154-bytes)。开发中试过公开权重初始化。最终导出的这组权重由本地脚本从零搜索得到，运行时无需任何参考程序或其他模型。

### 训练与独立核验

对训练图计算相同的特征并归一化。训练器先从权重全零的字符开始，在 93 个可打印字符中模拟退火搜索。随后用多分类对数损失的局部二次近似提出多字节修改，在真实训练样本上比较候选。最后直接优化正确类别与最强竞争类别的分差。搜索只替换离散字符，不做梯度下降。固定随机种子和搜索轮数重放入选的训练路径，开发时的其他候选不重跑。

| 阶段 | 验证集正确张数 | 验证准确率 |
|---|---:|---:|
| 初始字节搜索 | 4,419 / 5,000 | 88.38% |
| 局部二次近似与候选筛选 | 4,583 / 5,000 | 91.66% |
| 第一轮分差优化 | 4,602 / 5,000 | 92.04% |
| 第二轮分差优化 | 4,631 / 5,000 | 92.62% |

只核验当前模型可运行 `python -m mnist.experiments.verify154`。它先按二进制读取文件并检查长度，再把这一个文件放进新建的临时目录。隔离子进程只接收原图像素，逐张调用 `f`，主进程用标签计算分数。已核验的文件 SHA-256 为 `a5614fc973b5d103bdf82928ec6ee926fc52752c1f70171b47a80df7fa777c12`。

如需单独重训，运行 `python -m mnist.experiments.train154`，再运行 `python -m mnist.experiments.verify154`。在本机训练约 36 秒。只有重训需要 C++17 编译器，脚本临时编译退火搜索器。C++ 标准库的随机打乱实现、浮点库或编译选项改变时，搜索轨迹和结果可能不同。重新训练后用 `python -m mnist.experiments.evaluate` 和 `python -m mnist.demos.handwriting` 更新完整测试报告与演示。

## 从零复现原五个模型

在新目录解压项目后，建议使用 Python 3.12 和支持 C++17 的编译器。首次读取数据会从 CVDF 镜像下载所需的原始 gzip 文件，并按 [dataset.py](../mnist/dataset.py) 中的 SHA-256 和 IDX 头校验。重训生成的模型保存在 `models/`，评测报告保存在 `results/`。

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python -m mnist.experiments.train --dev
python -m mnist.experiments.train
python -m mnist.experiments.evaluate
python -m unittest -v
python -m mnist.demos.handwriting
python -m mnist.demos.verify
```

最后一步为可选的 JavaScript 全量核对，需 Node.js 18 或以上。打开网页本身不需要 Node.js。本机为 Apple Silicon，Python 3.12.13，NumPy 2.5.5，SciPy 1.18.1。编译器为 Apple Clang 21，单个 Fisher 训练特征矩阵约 1.37 GiB。独立目录完整重训耗时约 60 秒，五个导出文件均与首轮逐字节一致。

### 选型和验证

`python -m mnist.experiments.train --dev` 用随机种子 42 打乱训练样本，将前 55,000 张用于拟合，余下 5,000 张用于验证。PCA、GMM、岭回归和字节搜索均只接触拟合部分。下表列出主要的验证结果。固定方案后，`mnist.experiments.train` 保留频谱版的 55,000 / 5,000 划分并在全部训练图上重新拟合其他四个模型，`mnist.experiments.evaluate` 再载入文件算测试分数。

| 版本 | 验证准确率 |
|---|---:|
| 原始像素 + 岭回归 | 86.02% |
| 单视图 Fisher，正则系数倍率 1.5 | 98.60% |
| 单视图 Fisher，倍率 0.25 | 98.96% |
| 单视图 Fisher，倍率 0.05 | 99.08% |
| 原图与校正倾斜视图合并，倍率 0.05 | 99.30% |
| 合并视图，最近码字量化 | 99.24% |
| 合并视图，量化后再做三轮离散搜索 | 99.22% |

三轮离散搜索优化带正则项的训练平方误差，验证准确率比直接量化少对 1 张。为检验 Revo3 的离散搜索思路，保留了这一版本并如实列出对照。没有用测试标签选轮数。

### 从博客到手写数字

1. **提取局部特征。** [fisher.py](../mnist/experiments/fisher.py) 对每张图计算八个方向的边缘响应，使用三角形权重池化。每张图取 8×8 个局部块，每块 3×3 个单元，共 72 维。
2. **学习图像块的分布。** 从训练集随机抽 2,048 张图，用 131,072 个块拟合 PCA，保留 22 维并拼接横纵位置。在这些 24 维向量上用 20 轮 EM 拟合 128 个对角高斯分量。
3. **编码整图。** 按高斯后验概率累积标准化的一阶和二阶偏差。每张图得到 128 × 24 × 2 = 6,144 维 Fisher 向量，经带符号平方根及 L2 归一化。另用图像二阶矩估计水平倾斜，校正 80%，把两个视图的向量相加并归一化。手写数字不做左右镜像。
4. **求解十类打分。** 以中心化特征 X 和中心化独热标签 Y 求解 `(XᵀX + λI)W = XᵀY`，截距单独恢复。λ 取特征 Gram 矩阵对角均值的 0.05 倍。推理时取十个分数的最大值。

参考了[博客作者公开的跨任务实验](https://github.com/Trinkle23897/beating-neural-nets/tree/aac624e3ac3682996f44d6da2a541bda2cda7ade/four-cv-tasks)。这里针对 28×28 灰度数字重新设计了局部特征和视图，缩小字典，省去原实验的多路大词典、困难负样本重加权及校准。

### 从 Revo3 到字节编码

[compress.py](../mnist/experiments/compress.py) 沿用 Revo3 的幂次 15、16、17。对于字节 b，先在有符号 int64 中计算三个幂并允许溢出，再除以 2⁶³。256 个字节构成最多 256 个可用的三维向量。每类另存一个浮点比例因子。

将同一类连续三个权重作为一组，先选最近的向量，再固定其他组并枚举当前组的 256 个候选，最小化岭回归目标。每轮结束重新计算残差，最终重新计算截距。61,440 个浮点系数变成 20,480 个字节和 10 个缩放因子。字典、截距与文件开销仍需计入。

[tiny.py](../mnist/experiments/tiny.py) 另训两份独立代码。103 字节版对整图做 7×7 分块，每个类别用一个字符生成 49 个权重。154 字节版只取中间 16 列，分成 7×4 块，每类四个字符。两者先拟合小型线性模型，再从 93 个可直接写入字节字面量的可打印字符里逐个搜索，先优化对数损失，再优化训练集命中数。这部分保留了原版 154 字节的训练方式。

## 核验原始 Revo3 仿真

原仓库保留在本项目的同级目录。[check_revo.py](../mnist/experiments/check_revo.py) 使用已公开的 21 个字节和 MJCF 场景。原仓库在此提交仅公开了最终控制器、场景和查看程序，未提供生成它们的 CMA-ES、PySR 和坐标搜索训练脚本，因此这里只复跑已发布控制器。相关授权见 [REVO-LICENSE](licenses/REVO-LICENSE)。

```bash
uv pip install mujoco==4.2.0
# 如尚无同级仓库，先执行下面两行
git clone https://github.com/DavidLXu/revo3-heuristic-learning.git ../revo3-heuristic-learning
git -C ../revo3-heuristic-learning checkout 02a6f6889383f280f6ab8ff1b3fbbaef496f2983
# 使用已激活的 Python 环境
(cd ../revo3-heuristic-learning && python minimal.py)
python -m mnist.experiments.check_revo
```

原始 `minimal.py` 的 5,000 步按场景步长只覆盖 10 秒。核验脚本跑 10,000 步，即 20 秒。按世界坐标 z 轴角速度积分除以 2π 得 **5.7225 圈**，接近仓库报告的 5.74 圈。初始 26 步共 52 毫秒未检测到球接触，首次接触后没有断开。若计入启动阶段，无接触占 0.26%。种子 42 下，各轴独立均匀采样 ±3 mm 初始扰动，10 次均未掉球。这里以球未触地且球心始终高于 z=0 为判据。原仓库没有附测量代码，比较时需留意统计口径。详见[逐次仿真记录](../results/revo.json)。
