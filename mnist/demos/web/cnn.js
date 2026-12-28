const intro = () => t("Inside the 978-byte classifier", "978 字节分类器是怎样计算的");
const badge = () => "978 B";
const groups = () => t("FEATURES  ", "已累加  ");
const firstSample = 7;
const steps = () =>
  zh
    ? ["平移", "解码", "卷积", "复用", "平均", "分类"]
    : ["Views", "Weights", "Filters", "Reuse", "Average", "Scores"];
const names = () =>
  zh
    ? [
        "一张图，25 个视图",
        "493 字节解出 986 个参数",
        "八个卷积核读取局部笔画",
        "同一组卷积核用四次",
        "把 25 个视图汇总成 48 个特征",
        "分数最高的数字胜出",
      ]
    : [
        "One digit, 25 views",
        "493 bytes unpack into 986 parameters",
        "Eight filters read the strokes",
        "One kernel, four residual steps",
        "25 views become 48 features",
        "The highest score wins",
      ];
const subs = () =>
  zh
    ? [
        "四边补零，再从横纵各五个位置取出 28 × 28 的图像。",
        "每个字节先减去偏移量，再通过余数和整数商还原两个 −7 到 7 的整数。",
        "中心视图的 3 × 3 像素与卷积核逐项相乘，再加偏置。ReLU 将负值截为零。",
        "每两次残差卷积之后，用 2 × 2 最大池化将宽和高分别减半。",
        "平均池化将每个通道缩到 3 × 2。对 25 个视图中的对应特征取平均。",
        "从十个偏置出发，依次累加 48 个特征的贡献。柱长表示原始分数。",
      ]
    : [
        "Zero padding lets the 28 × 28 window shift by up to two pixels on each axis.",
        "Subtract the byte offset, then use the remainder and quotient to recover two integers from −7 to 7.",
        "Multiply a 3 × 3 patch by a filter, sum the products and add the bias. ReLU clips negative values to zero.",
        "After every two residual steps, 2 × 2 max pooling halves the width and height.",
        "Average pooling leaves 3 × 2 values per channel. Average each feature across all 25 views.",
        "Start with ten biases and add each of the 48 feature contributions. The bars show raw scores.",
      ];
const details = () =>
  zh
    ? [
        "图像只在水平和竖直方向平移。中间一格就是原图。25 份输入共享全部参数，代价是多做计算。",
        "程序使用 Latin-1 字符串保存 493 个字节。每个字节有 15 × 15 种组合。上排和下排分别还原参数数组的前半段和后半段。",
        "橙框标出一个输入窗口和对应输出。轮流展示第 1、3、5、7 个卷积核。每张特征图单独调节亮度，第二个初始卷积核全部为零。",
        "两个低秩因子相乘后得到共享卷积核 K。每一步把卷积结果和原特征相加，再经过 ReLU。图中展示的是中心视图的八个通道。",
        "每行代表一个视图，每六列来自一个通道。高亮列中 25 个数的平均值，就是底部对应的一个输出特征。其余 47 列同理。",
        "柱状图逐项累加，是矩阵乘法的分解演示。最终分数来自实际推理。f(X) 直接返回最大分数的下标，没有转换为概率。",
      ]
    : [
        "The center tile is the original image. The other 24 are translated copies. All 25 share one set of parameters, trading more computation for a small file.",
        "The Latin-1 string stores two base-15 digits per byte. The upper and lower grids reconstruct the first and second halves of the parameter vector.",
        "The orange boxes link a window to its response. Filters 1, 3, 5 and 7 take turns. Each map has its own display scale. The second initial filter has all-zero weights.",
        "Two low-rank factors form the shared convolution kernel K. Each step adds the convolution to the current features, then applies ReLU. The eight channels shown are from the center view.",
        "Each row is one view. Each group of six columns comes from one channel. The highlighted column contributes its mean to one of the 48 output features.",
        "The growing bars illustrate the matrix product one term at a time. Final scores come directly from the recorded forward pass. The model returns the index with the largest score without applying softmax.",
      ];
const code = [
  "unfold(X, kernel_size=28, padding=2)",
  "a = byte − 18     →     a % 15 − 7,  a // 15 − 7",
  "x = relu(conv2d(x, w, b / 6, padding=1))",
  "x = relu(x + conv2d(x, K, c, padding=1))",
  "v = avg_pool2d(x, (3, 4), (2, 3)).mean(0).flatten()",
  "f(X) = argmax(h @ v + 15 * z)",
];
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
  s.limit = Math.ceil(Math.max(...s.scores.flat().map(Math.abs)) / 100) * 100;
}
function views(s, p) {
  const x = 88,
    y = 207,
    n = 280;
  tile(s.tiles[12], x, y, n);
  for (let i = 1; i < 28; i++) {
    rule(x + i * 10, y, x + i * 10, y + n, "#08151f55");
    rule(x, y + i * 10, x + n, y + i * 10, "#08151f55");
  }
  corners(x - 6, y - 6, n + 12, mint);
  label(t("INPUT  /  28 × 28", "原图  /  28 × 28"), 228, 549);
  const a = Math.min(24, Math.floor(p * 25));
  center("5 × 5", 520, 303, 40, mint);
  arrow(411, 629, 348, (p * 3) % 1);
  label("±2 px", 520, 394, soft, 22);
  for (let i = 0; i < 25; i++) {
    const u = 706 + (i % 5) * 74,
      v = 172 + Math.floor(i / 5) * 74;
    ctx.globalAlpha = 0.46 + 0.54 * ease((p - i * 0.017) * 5 + 0.12);
    tile(s.tiles[i], u, v, 66);
    ctx.globalAlpha = 1;
    if (i === 12) box(u - 2, v - 2, 70, 70, mint, 3, 1.8);
    if (i === a) box(u - 2, v - 2, 70, 70, orange, 3, 3);
  }
  label("Δx " + sign(2 - (a % 5)) + "     Δy " + sign(2 - Math.floor(a / 5)), 887, 554, orange, 21);
}
function byteGrid(x, y, d, kind, i) {
  for (let j = 0; j < 493; j++) {
    const a = M.bytes[j] - M.offset;
    const c = kind === 0 ? blueScale[M.bytes[j]] : signed[kind === 1 ? a % 15 : Math.floor(a / 15)];
    ctx.fillStyle = c;
    ctx.fillRect(x + (j % 29) * d, y + Math.floor(j / 29) * d, d - 1, d - 1);
  }
  const u = x + (i % 29) * d,
    v = y + Math.floor(i / 29) * d;
  box(u - 4, v - 4, d + 7, d + 7, bg, 1, 6);
  box(u - 4, v - 4, d + 7, d + 7, ink, 1, 3);
}
function weights(s, p) {
  const i = [0, 56, 266, 391][Math.min(3, Math.floor(p * 4))],
    v = M.bytes[i],
    a = v - M.offset;
  byteGrid(45, 253, 12, 0, i);
  byteGrid(855, 181, 9, 1, i);
  byteGrid(855, 385, 9, 2, i);
  label(t("493 PACKED BYTES", "493 个字节"), 219, 219, blue);
  label("byte[" + i + "] = " + v, 219, 492, ink, 22);
  label(t("REMOVE OFFSET", "去掉偏移"), 616, 212);
  center(v + " − " + M.offset + " = " + a, 616, 263, 36);
  rule(452, 308, 778, 308);
  label(a + " % 15 − 7 = " + sign((a % 15) - 7), 616, 359, mint, 23);
  label(a + " // 15 − 7 = " + sign(Math.floor(a / 15) - 7), 616, 417, orange, 23);
  label(t("FIRST 493", "前 493 个"), 986, 353, mint, 17);
  label(t("LAST 493", "后 493 个"), 986, 556, orange, 17);
  arrow(420, 801, 480, (p * 4) % 1);
}
function filters(s, p) {
  const [ch, r, c, dot, out] = s.focus[Math.min(3, Math.floor(p * 4))],
    x = 51,
    y = 209;
  tile(s.tiles[12], x, y, 280);
  corners(x - 5, y - 5, 290, mint);
  const a = x + (c - 1) * 10,
    b = y + (r - 1) * 10;
  box(a, b, 30, 30, bg, 1, 5);
  box(a, b, 30, 30, orange, 1, 3);
  label(t("CENTER VIEW", "中心视图"), 191, 534);
  arrow(349, 414, 345, (p * 8) % 1);
  label(t("FILTER ", "卷积核 ") + two(ch + 1), 522, 216, orange);
  for (let j = 0; j < 9; j++) {
    const v = M.filters[ch][j],
      u = 436 + (j % 3) * 59,
      l = 249 + Math.floor(j / 3) * 59;
    box(u, l, 55, 55, signed[v + 7], 5);
    label(v, u + 27, l + 29, Math.abs(v) > 3 ? bg : ink, 26);
  }
  const b0 = M.bias[ch];
  label(dot.toFixed(2) + (b0 < 0 ? " − " : " + ") + Math.abs(b0).toFixed(2), 522, 461, ink, 20);
  label("ReLU → " + out.toFixed(2), 522, 501, mint, 20);
  arrow(630, 687, 345, (p * 8) % 1);
  maps(s, 0, 710, 232, 104, ch, r, c);
  label(t("8 CHANNELS  /  28 × 28", "8 个通道  /  28 × 28"), 932, 534);
}
function shared(s, p) {
  const k = Math.min(5, Math.floor(6 * p)),
    pool = k === 2 || k === 5,
    num = [1, 2, 0, 3, 4, 0][k];
  const dims = [28, 28, 28, 14, 14, 14, 7];
  const col = pool ? orange : mint;
  label(t("INPUT", "输入") + "   8 × " + dims[k] + " × " + dims[k], 259, 201, soft);
  label(t("OUTPUT", "输出") + "   8 × " + dims[k + 1] + " × " + dims[k + 1], 941, 201, col);
  maps(s, k, 37, 240, 104);
  maps(s, k + 1, 720, 240, 104);
  center(pool ? t("Max pool", "最大池化") : t("Pass ", "卷积 ") + num + " / 4", 600, 302, 26, col);
  arrow(508, 692, 352, (p * 6) % 1, col);
  label(pool ? "2 × 2" : "ReLU(x + K∗x + c)", 600, 397, ink, pool ? 23 : 17);
  for (let i = 0; i < 6; i++) {
    const active = k === i,
      isPool = i % 3 === 2,
      x = 173 + 171 * i;
    if (i < 5) rule(x + 51, 523, x + 120, 523, line, 2);
    const color = isPool ? orange : mint;
    box(x - 53, 502, 106, 42, active ? color : panel, 8);
    label(
      isPool ? t("POOL", "池化") : "K · " + [1, 2, 0, 3, 4, 0][i],
      x,
      524,
      active ? bg : soft,
      18,
    );
  }
}
function average(s, p) {
  const col = Math.min(47, Math.floor(48 * p)),
    px = 54,
    py = 213;
  const ramp = (v) => thermal[Math.round(255 * Math.sqrt(Math.min(1, v / s.scale)))];
  for (let j = 0; j < 48; j++) {
    const x = px + 16 * j;
    if (j % 6 === 0) label(t("CH ", "通道 ") + (1 + j / 6), x + 46, 187, soft, 16);
    for (let i = 0; i < 25; i++) {
      ctx.fillStyle = ramp(s.pool[i][j]);
      ctx.fillRect(x, py + i * 11, j % 6 === 5 ? 12 : 15, 10);
    }
    ctx.fillStyle = j <= col ? ramp(s.features[j]) : line;
    ctx.fillRect(x, 509, j % 6 === 5 ? 12 : 15, 24);
  }
  let xx = px + 16 * col;
  box(xx - 2, py - 3, 18, 280, orange, 2, 2);
  box(xx - 2, 506, 18, 30, orange, 2, 2);
  rule(xx + 7, 491, xx + 7, 504, orange, 2);
  label(t("48 MEAN VALUES", "48 个均值"), 438, 555, mint, 18);
  label(t("FEATURE", "特征") + " " + two(col + 1), 1005, 247, orange, 21);
  center(t("25 views", "25 个视图"), 1005, 306, 39);
  label("↓   mean   ↓", 1005, 361, soft, 20);
  center(s.features[col].toFixed(2), 1005, 421, 50, mint);
  label("8 × 3 × 2 = 48", 1005, 500, soft, 21);
}
const scenes = [views, weights, filters, shared, average, scores];
