// The CNN is a separate baseline. All maps and scores come from its recorded forward pass.
const firstSample = 7;
const intro = () => t("How the CNN reads a digit", "CNN 怎样识别数字？");
const badge = () => t("978 bytes   ·   CNN baseline", "978 字节   ·   神经网络对照组");
const steps = () =>
  zh
    ? ["平移", "解码", "卷积", "复用", "平均", "得分"]
    : ["Shift", "Decode", "Filters", "Reuse", "Average", "Scores"];
const headings = () =>
  zh
    ? [
        ["同一个数字，", "25 个位置"],
        ["一个字节存下", "两个参数"],
        ["每次看", "九个像素"],
        ["同一组卷积核", "用四次"],
        ["把 25 份结果", "取平均"],
        ["选出", "得分最高的数字"],
      ]
    : [
        ["One digit, ", "25 positions"],
        ["Store two numbers in ", "one byte"],
        ["Read ", "nine pixels at a time"],
        ["Use the same filters ", "four times"],
        ["Average ", "the 25 views"],
        ["Pick ", "the highest score"],
      ];
const subs = () =>
  zh
    ? [
        "上下左右各移最多两个像素，得到 5 × 5 种位置。",
        "每个参数有 15 种取值，两个参数共 225 种组合。",
        "用 3 × 3 的小窗口找笔画。紫色越深，响应越强。",
        "每做两次卷积，就把图像的宽和高各减半。",
        "每一列有 25 个数，取平均后得到一个特征。",
        "从每个数字的初始分数开始，加上 48 个特征的贡献。",
      ]
    : [
        "Shift by up to two pixels each way to get a 5 × 5 set of views.",
        "Each number has 15 possible values. A pair has just 225 combinations.",
        "A 3 × 3 filter finds strokes. Deeper purple means a stronger response.",
        "After every two passes, halve the width and height.",
        "Each column holds 25 values. Their average gives one feature.",
        "Start with a bias for each digit. Add the contributions of all 48 features.",
      ];
const details = () =>
  zh
    ? [
        "用零填充边界，再从横纵各五个位置取出 28 × 28 的图像。中间一格就是原图。25 份输入共享全部参数。",
        "以第一个字节为例，先减去偏移量，再除以 15。余数和整数商分别减 7，就得到两个参数。493 个字节共保存 986 个参数。",
        "左侧框里的九个像素分别乘以对应的权重，求和后加偏置。ReLU 将负值截为零。右图标出对应的位置，依次展示八个卷积核中的四个。",
        "每一步都将卷积结果与输入相加，再经过 ReLU。最大池化在每个 2 × 2 区域中保留最大值。这里展示中心视图的八个通道，每个通道单独调整显示亮度。",
        "每个视图有八个通道，平均池化后每个通道剩下 3 × 2 个数。把 25 个视图的对应位置取平均，得到 48 个特征。",
        "逐项累加是为了展示矩阵乘法。最后一帧使用真实推理结果。分数可以是负数，没有换算成概率。",
      ]
    : [
        "Zero padding allows 28 × 28 crops at five positions on each axis. The center tile is the original image. All 25 views share the same parameters.",
        "Subtract the offset from the first byte and divide by 15. Subtract 7 from the remainder and the integer quotient to obtain the pair. All 493 bytes together encode 986 parameters.",
        "Multiply the nine pixels inside the box by the filter weights, sum the products and add the bias. ReLU clips negative values to zero. The right image shows the same location for four of the eight filters in turn.",
        "Each pass adds the convolution to the current features and applies ReLU. Max pooling keeps the largest value in each 2 × 2 region. These eight channels show the center view, each scaled for visibility.",
        "Average pooling leaves 3 × 2 values for each of eight channels. Averaging the corresponding values across 25 views gives 48 features.",
        "The bars illustrate the matrix product one feature at a time. Final scores come from the recorded forward pass. They can be negative and are displayed without converting to probabilities.",
      ];
const code = [
  "unfold(X, kernel_size=28, padding=2)",
  "a = byte - 18     →     a % 15 - 7,  a // 15 - 7",
  "x = relu(conv2d(x, w, b / 6, padding=1))",
  "x = relu(x + conv2d(x, K, c, padding=1))",
  "v = avg_pool2d(x, (3, 4), (2, 3)).mean(0).flatten()",
  "return int((h @ v + z * 15).argmax())",
];
const scenes = [views, weights, filters, shared, average, scores];
function cache(s) {
  if (s.tiles) return;
  const a = digits(s.views);
  s.tiles = Array.from({ length: 25 }, (_, i) => bitmap(a, 784 * i, 28, gray));
  s.layers = s.maps.map((raw, i) => {
    const data = digits(raw),
      n = [28, 28, 28, 14, 14, 14, 7][i];
    return Array.from({ length: 8 }, (_, j) => bitmap(data, j * n * n, n, heat));
  });
  s.input = s.tiles[12];
  s.scale = Math.max(...s.pool.flat());
  s.limit = Math.max(...s.scores.flat().map(Math.abs)) * 1.04;
}
function views(s, p) {
  const count = Math.floor(24 * ease(p / 0.85));
  tile(s.tiles[count], 136, 201, 266);
  caption(
    "x  " + sign(2 - (count % 5)) + "       y  " + sign(2 - Math.floor(count / 5)),
    269,
    512,
  );
  center("5 × 5", 553, 304, 58, "accent");
  arrow(466, 640, 375, p * 1.6);
  s.tiles.forEach((v, i) => {
    const x = 735 + (i % 5) * 70,
      y = 178 + Math.floor(i / 5) * 70;
    ctx.globalAlpha = i > count ? 0.27 : 1;
    tile(v, x, y, 64, 10);
    ctx.globalAlpha = 1;
    if (i === count) highlight(x - 1, y - 1, 66, 66, 10);
  });
}
function weights(s, p) {
  const v = M.bytes[0],
    a = v - M.offset;
  center(v, 187, 344, 112, "accent");
  caption(t("First byte", "第一个字节"), 187, 458);
  arrow(313, 419, 347, p * 3);
  center(v + " − " + M.offset, 569, 270, 38, soft);
  center(a, 569, 358, 84, ink);
  caption(t("Remove the offset", "减去偏移量"), 569, 458);
  arrow(719, 802, 347, (p - 0.18) * 3);
  center("÷ 15", 760, 304, 30, violet);
  [a % 15, Math.floor(a / 15)].forEach((value, i) => {
    const y = 248 + i * 176;
    caption(i ? t("Quotient", "整数商") : t("Remainder", "余数"), 967, y - 30);
    center(value + " − 7 = ", 928, y + 26, 37, ink);
    center(
      ease((p - 0.22 - i * 0.22) * 5) === 1 ? sign(value - 7) : "?",
      1062,
      y + 24,
      56,
      "accent",
    );
  });
}
function filters(s, p) {
  const [ch, r, c, , out] = s.focus[Math.min(3, Math.floor(4 * p))];
  tile(s.input, 87, 198, 280);
  highlight(87 + (c - 1) * 10, 198 + (r - 1) * 10, 30, 30, 4);
  caption(t("Input", "输入"), 227);
  arrow(396, 463, 338, (p * 4) % 1);
  M.filters[ch].forEach((v, j) => {
    const x = 493 + (j % 3) * 74,
      y = 229 + Math.floor(j / 3) * 74;
    box(x, y, 68, 68, pale, 14);
    center(v, x + 34, y + 35, 32, violet);
  });
  caption(t("Filter ", "卷积核 ") + (ch + 1), 601);
  arrow(737, 804, 338, (p * 4) % 1);
  tile(s.layers[0][ch], 833, 198, 280);
  highlight(833 + c * 10, 198 + r * 10, 10, 10, 3);
  caption(t("Response  ", "响应值  ") + out.toFixed(2), 973);
}
function shared(s, p) {
  const k = Math.min(5, Math.floor(p * 6)),
    pooling = k % 3 === 2,
    dims = [28, 28, 28, 14, 14, 14, 7];
  rowOfMaps(s.layers[k], 57, 235, 432);
  rowOfMaps(s.layers[k + 1], 711, 235, 432);
  center(
    pooling ? t("Max pool", "最大池化") : t("Pass ", "卷积 ") + [1, 2, 0, 3, 4, 0][k] + " / 4",
    600,
    314,
    30,
    "accent",
  );
  arrow(515, 685, 371, (p * 6) % 1);
  for (const [j, x] of [
    [k, 273],
    [k + 1, 927],
  ])
    caption(dims[j] + " × " + dims[j], x, 509);
}
function average(s, p) {
  const col = Math.min(47, Math.floor(ease(p / 0.94) * 48));
  const shade = (v) => featureColors[Math.round(255 * Math.sqrt(clamp(v / s.scale)))];
  for (let j = 0; j < 48; j++) {
    const x = 85 + 14 * j;
    for (let i = 0; i < 25; i++) box(x, 196 + i * 11, 12, 9, shade(s.pool[i][j]), 2);
    box(x, 492, 12, 23, j <= col ? shade(s.features[j]) : line, 3);
  }
  highlight(83 + col * 14, 192, 16, 280, 4);
  highlight(83 + col * 14, 489, 16, 29, 4);
  center(t("Feature ", "特征 ") + (col + 1) + " / 48", 966, 259, 30, soft);
  center(s.features[col].toFixed(2), 966, 356, 71, "accent");
  caption(t("Mean of 25 values", "25 个数的平均值"), 966, 451);
}
function posterFeatures(s) {
  rowOfMaps(s.layers[6], 456, 274, 288);
  caption(t("8 maps → 48 features", "8 张图 → 48 个特征"), 600, 515);
}
