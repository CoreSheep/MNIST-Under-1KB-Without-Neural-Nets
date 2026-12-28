// Hand-crafted gradients and one linear classifier. No neural network runtime.
const firstSample = 9;
const intro = () => t("MNIST without neural nets", "不用神经网络识别 MNIST");
const badge = () =>
  t(
    "979 B  ·  WITHOUT NEURAL NETS    /    Inspired by Jiayi Weng",
    "979 B  ·  无神经网络    /    灵感来自 Jiayi Weng 的博客",
  );
const groups = () => t("ROWS  ", "已累加行数  ");
const steps = () =>
  zh
    ? ["校正", "边缘", "方向", "汇总", "解码", "分类"]
    : ["Deskew", "Edges", "Angles", "Pooling", "Weights", "Scores"];
const names = () =>
  zh
    ? [
        "先把倾斜的笔迹扶正",
        "哪里有明暗变化？",
        "把边缘按八个方向拆开",
        "从八张图提取 288 个特征",
        "一个字节存五个权重",
        "十个分数，取最大的一个",
      ]
    : [
        "Straighten the handwriting",
        "Find the edges",
        "Separate eight directions",
        "Turn eight maps into 288 features",
        "Five weights fit in one byte",
        "Pick the highest of ten scores",
      ];
const subs = () =>
  zh
    ? [
        "根据像素的亮度分布估计倾斜程度，再把各行向相反方向移动，校正 75% 的倾斜。",
        "比较左右、上下相邻像素的亮度，得到两个方向的梯度。绿色和橙色代表相反的变化方向。",
        "把梯度投影到每隔 45° 的八个方向。只保留正值，亮色表示响应更强。",
        "在每个方向上，用 6 × 6 个高斯窗口汇总边缘强度，再按位置归一化。",
        "每个权重只有 −1、0、1 三种取值。五个权重共有 243 种组合，一个字节就能容纳。",
        "把 288 个特征与每类的权重相乘并求和。柱长表示程序实际计算的分数。",
      ]
    : [
        "Estimate slant from pixel intensities, then shift each row to correct 75% of the tilt.",
        "Compare neighboring pixels across rows and columns. Green and orange mark opposite changes.",
        "Project each gradient onto eight directions, 45° apart. Keep only the positive responses.",
        "Pool each direction on a 6 × 6 grid with Gaussian weights. Normalize across directions at each location.",
        "Each weight is −1, 0 or 1. Five weights have just 243 possible combinations, so they fit in one byte.",
        "Multiply 288 features by each digit’s weights and add them up. The bars show the actual scores.",
      ];
const details = () =>
  zh
    ? [
        "左侧是原图，右侧是校正结果。程序只做一次仿射变换。动画补充了中间位置，方便观察每一行的位移。",
        "亮度从左向右增加时，水平梯度为正。垂直梯度沿图像从上向下计算。这里的梯度描述像素的空间变化，训练不用梯度下降。",
        "箭头指向亮度增加的方向。同一笔画的两侧会激活不同的方向。程序将正响应取三次方，突出较强的边缘。",
        "橙圈标出一个高斯窗口的中心及范围示意。每个位置的八个方向分别除以该处总响应加上微小常数，再开平方。",
        "576 个编码字节存下 2,880 个权重。解码时直接用 0、1、2 表示 −1、0、1，相当于给十类分数加上相同的量，最大值的位置不变。",
        "动画每次累加同一方向的一行，即六个特征。最后一帧直接读取原程序 argmax 的输入。分数没有换算成概率。",
      ]
    : [
        "The classifier applies one affine transform. Intermediate positions illustrate how far each row moves from the original on the left to the corrected sample on the right.",
        "A positive horizontal gradient means brightness increases to the right. The vertical gradient runs down the image. These gradients measure changes in pixels. Training uses no gradient descent.",
        "The arrow points toward increasing brightness. Opposite sides of a stroke respond to different directions. Cubing the positive responses emphasizes strong edges.",
        "The ring marks a Gaussian window. At each location, divide each directional response by the local total plus a small constant, then take the square root.",
        "576 packed bytes hold 2,880 weights. Using the decoded values 0, 1, 2 in place of −1, 0, 1 adds the same constant to every class score and preserves the winner.",
        "The replay adds one row of six features at a time. Final scores are the actual values passed to argmax. They are unnormalized.",
      ];
const code = [
  "s = 0.75 × Σ(xyI) / (1 + Σ(y²I))",
  "gy, gx = gradient(deskewed)",
  "response = max(0, gx × cos(θ) − gy × sin(θ))",
  "H = R @ (response ** 3) @ R.T",
  "digit[k] = (byte // 3**k) % 3",
  "f(X) = argmax(weights @ features)",
];
const scenes = [deskew, edges, angles, pooling, decode, scores];
function cache(s) {
  if (s.input) return;
  const bytes = digits(s.shears),
    buf = digits(s.angles);
  s.frames = Array.from({ length: 17 }, (_, i) => bitmap(bytes, i * 784, 28, gray));
  s.input = s.frames[0];
  s.positiveOnly = true;
  const gradients = Array.from({ length: 256 }, (_, i) =>
    blend(dark, i < 128 ? gold : green, Math.abs(i - 128) / 128),
  );
  s.dx = bitmap(digits(s.gx), 0, 28, gradients);
  s.dy = bitmap(digits(s.gy), 0, 28, gradients);
  s.strength = bitmap(digits(s.magnitude), 0, 28, heat);
  s.layers = [Array.from({ length: 8 }, (_, i) => bitmap(buf, i * 784, 28, heat))];
  s.limit = Math.max(...s.scores.at(-1)) * 1.05;
}
function deskew(s, p) {
  const progress = ease((p - 0.06) * 1.45),
    k = Math.round(16 * progress);
  for (const [x, idx] of [
    [100, 0],
    [820, k],
  ]) {
    tile(s.frames[idx], x, 209, 280);
    for (let i = 1; i < 28; i++) {
      rule(x + 10 * i, 209, x + 10 * i, 489, "#07162040");
      rule(x, 209 + i * 10, x + 280, 209 + i * 10, "#07162040");
    }
    const skew = s.slope * (4 / 3 - idx / 16) * 105;
    rule(x + 140 - skew, 244, x + 140 + skew, 454, idx ? mint : orange, 2.4);
    corners(x - 6, 203, 292, idx ? mint : orange);
  }
  center(Math.round((k * 75) / 16) + "%", 600, 305, 56, mint);
  arrow(449, 751, 353, (p * 2) % 1);
  label(t("SLANT CORRECTION", "倾斜校正"), 600, 402, soft);
  label(t("INPUT  /  28 × 28", "原图  /  28 × 28"), 240, 536, ink);
  label(t("HORIZONTAL SHEAR", "水平错切"), 960, 536, ink);
}
function edges(s, p) {
  const scan = Math.floor(ease(p) * 27) * 9;
  for (const [x, img, title] of [
    [49, s.frames[16], t("DESKEWED", "校正后")],
    [333, s.dx, t("HORIZONTAL", "水平梯度")],
    [617, s.dy, t("VERTICAL", "垂直梯度")],
    [901, s.strength, t("MAGNITUDE", "梯度幅度")],
  ]) {
    tile(img, x, 226, 252);
    rule(x, 230 + scan, x + 252, 230 + scan, ink, 1.8);
    label(title, x + 126, 522);
  }
  label("∂x", 459, 195, mint, 24);
  label("∂y", 743, 195, mint, 24);
  label("√(∂x² + ∂y²)", 1027, 195, mint, 20);
}
function angles(s, p) {
  const j = Math.min(7, Math.floor(p * 8)),
    theta = (j * Math.PI) / 4;
  tile(s.frames[16], 60, 231, 224);
  corners(54, 225, 236, mint);
  label(t("DESKEWED", "校正后"), 172, 514);
  const x = 475,
    y = 337;
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4,
      active = i === j;
    rule(x, y, x + Math.cos(a) * 83, y - Math.sin(a) * 83, active ? orange : line, active ? 5 : 2);
    point(x + Math.cos(a) * 83, y - Math.sin(a) * 83, active ? 8 : 4, active ? orange : soft);
  }
  point(x, y, 6, ink);
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(-theta);
  for (const sign of [-1, 1]) rule(83, 0, 66, sign * 12, orange, 5);
  ctx.restore();
  center(j * 45 + "°", 475, 482, 37, orange);
  mapsHog(s, j);
  label(t("8 DIRECTIONS", "8 个方向"), 899, 514);
}
function mapsHog(s, j) {
  for (let i = 0; i < 8; i++) {
    const x = 647 + (i % 4) * 130,
      y = 202 + Math.floor(i / 4) * 149;
    tile(s.layers[0][i], x, y, 112);
    if (i === j) box(x - 3, y - 3, 118, 118, orange, 3, 3);
    label(i * 45 + "°", x + 56, y + 130, i === j ? orange : soft, 16);
  }
}
function pooling(s, p) {
  const j = Math.min(7, Math.floor(p * 8)),
    map = s.features[j];
  const k = map.indexOf(Math.max(...map));
  tile(s.layers[0][j], 65, 207, 280);
  corners(59, 201, 292, mint);
  for (let i = 0; i < 36; i++) {
    const x = 65 + 45 + 38 * (i % 6),
      y = 207 + 45 + 38 * Math.floor(i / 6);
    point(x, y, 3, i === k ? orange : "#bed5e0bb");
    if (i === k) {
      ctx.strokeStyle = orange;
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.arc(x, y, 27, 0, Math.PI * 2);
      ctx.stroke();
    }
  }
  arrow(371, 501, 348, (p * 8) % 1);
  label(j * 45 + "°", 205, 535, orange, 23);
  for (let i = 0; i < 8; i++) {
    const x = 540 + (i % 4) * 153,
      y = 189 + Math.floor(i / 4) * 184;
    for (let n = 0; n < 36; n++) {
      box(
        x + (n % 6) * 22,
        y + Math.floor(n / 6) * 22,
        20,
        20,
        thermal[Math.round(255 * s.features[i][n])],
        1,
      );
    }
    if (i === j) {
      box(x - 5, y - 5, 140, 140, orange, 4, 2);
      box(x + (k % 6) * 22, y + Math.floor(k / 6) * 22, 20, 20, orange, 1, 3);
    }
    label(i * 45 + "°", x + 65, y + 155, i === j ? orange : soft, 17);
  }
  label("8 × 6 × 6", 437, 305, soft, 19);
  center("288", 437, 395, 34, mint);
}
function decode(s, p) {
  const i = [0, 123, 236, 391, 541][Math.min(4, Math.floor(p * 5))],
    v = M.bytes[i];
  for (let j = 0; j < 576; j++) {
    const x = 55 + (j % 24) * 13,
      y = 190 + Math.floor(j / 24) * 13;
    box(x, y, 12, 12, blueScale[M.bytes[j]]);
  }
  box(52 + (i % 24) * 13, 187 + Math.floor(i / 24) * 13, 18, 18, orange, 1, 3);
  label(t("576 BYTES", "576 字节"), 211, 538, blue);
  arrow(398, 537, 351, (p * 5) % 1);
  center(v, 467, 304, 42, ink);
  label(t("BYTE", "字节") + " " + i, 467, 394, soft, 17);
  for (let j = 0; j < 5; j++) {
    const x = 589 + j * 115,
      d = Math.floor(v / 3 ** j) % 3;
    label("3" + ["⁰", "¹", "²", "³", "⁴"][j], x + 45, 249, soft, 24);
    box(x, 296, 90, 90, [gold, dark, green].map((c) => "rgb(" + c.join(",") + ")")[d], 9);
    center(d, x + 45, 343, 37, d === 1 ? ink : bg);
    label(sign(d - 1), x + 45, 438, [orange, soft, mint][d], 24);
  }
  label(t("BASE-3 DIGITS", "三进制数位"), 862, 194, soft, 19);
  label(t("SIGNED WEIGHTS", "对应的三值权重"), 862, 487, soft, 19);
  label("576 × 5 = 2,880", 862, 541, mint, 22);
}
