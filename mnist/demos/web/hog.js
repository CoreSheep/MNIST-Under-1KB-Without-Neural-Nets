// Fixed image features and a linear classifier. Each step follows the selected image.
const firstSample = 9;
const intro = () => t("How the HOG classifier reads a digit", "HOG 怎样识别数字？");
const badge = () => t("979 bytes   ·   No neural networks", "979 字节   ·   不用神经网络");
const steps = () =>
  zh
    ? ["校正", "边缘", "方向", "汇总", "权重", "得分"]
    : ["Straighten", "Edges", "Directions", "Features", "Weights", "Scores"];
const headings = () =>
  zh
    ? [
        ["把倾斜的笔迹", "扶正"],
        ["比较亮度，", "找到笔画边缘"],
        ["从八个方向", "看笔画"],
        ["把笔画变成 ", "288 个数"],
        ["一个字节存下", "五个权重"],
        ["选出", "得分最高的数字"],
      ]
    : [
        ["Straighten ", "the digit"],
        ["Find ", "the edge of a stroke"],
        ["Look in ", "eight directions"],
        ["Turn strokes into ", "288 numbers"],
        ["Fit five weights in ", "one byte"],
        ["Pick ", "the highest score"],
      ];
const subs = () =>
  zh
    ? [
        "逐行左右移动像素，校正原来倾斜程度的 75%。",
        "左右两侧的亮度差越大，边缘就越明显。",
        "箭头指向由暗变亮的方向。紫色越深，变化越强。",
        "每个方向保留 6 × 6 个数，八个方向共 288 个。",
        "五个权重共 243 种组合，一个字节能表示 256 种。",
        "每个数字都有一组权重。把特征乘以权重，再相加。",
      ]
    : [
        "Slide each row sideways to correct 75% of the tilt.",
        "A bigger change in brightness means a sharper edge.",
        "The arrow points from dark to light. Deeper purple means a stronger edge.",
        "Keep 6 × 6 numbers per direction. Eight directions give 288.",
        "Five weights have 243 possible combinations. A byte holds 256.",
        "For each digit, multiply the features by its weights and add them up.",
      ];
const details = () =>
  zh
    ? [
        "左侧是原图，右侧逐步展示各行的位移。程序根据亮度分布估计倾斜程度，一次完成校正。",
        "选取水平亮度增加最快的位置。右边减去左边，再除以两个像素的距离，就得到水平梯度。上下方向同理。训练用岭回归和离散搜索，无需反向传播或梯度下降。",
        "每隔 45° 测量一次亮度变化。只保留正值，再取三次方来突出强边缘。八个方向共用同一张校正图。",
        "圆环标出一个加权区域。越靠近圆心的像素占比越大。每个位置的八个方向一起归一化，再开平方。",
        "第一字节的十进制值为 67。依次除以 1、3、9、27、81，取整数部分再对 3 取余。程序直接用 0、1、2 打分，给每个数字增加同样的分数，不影响排名。",
        "每次累加同一行的六个特征。最后的分数直接来自 f(X)，没有换算成概率。标签只用来核对结果。",
      ]
    : [
        "The left image stays fixed. The right image shows how far each row moves. The classifier estimates tilt from brightness and applies a single shear.",
        "Find the strongest rise in brightness across a row. Subtract the left value from the right and divide by the two-pixel distance. Repeat vertically. Training uses ridge regression and a discrete search, with no backpropagation or gradient descent.",
        "Measure the change every 45°. Keep positive responses and cube them to emphasize strong edges. All eight directions use the same straightened image.",
        "The ring marks one pooling window. Pixels near its center count more. At each position, normalize across the eight directions and take the square root.",
        "The first byte is 67. Divide by 1, 3, 9, 27 and 81 in turn, discard the fraction and take each remainder modulo 3. Scoring with 0, 1, 2 adds the same amount to all ten scores and preserves the winner.",
        "Each step adds a row of six features. The final values are the raw scores from f(X). The label is used only to check the prediction.",
      ];
const code = [
  "s = .75 * (a.T*a*X).sum() / (1 + (a*a*X).sum())",
  "gy, gx = np.gradient(image)",
  "D = np.exp(.25j*np.pi*np.c_[:8])[:, :, None]",
  "H = R @ ((gx + 1j*gy) * D).real.clip(0)**3 @ R.T",
  "weights = (b // 3**np.c_[:5] % 3).reshape(10, 288)",
  "return int(np.argmax(weights @ features.ravel()))",
];
const scenes = [deskew, edges, angles, pooling, decode, scores];
function cache(s) {
  if (s.input) return;
  const bytes = digits(s.shears),
    buf = digits(s.angles);
  s.frames = Array.from({ length: 17 }, (_, i) => bitmap(bytes, i * 784, 28, gray));
  s.input = s.frames[0];
  s.positiveOnly = true;
  s.layers = Array.from({ length: 8 }, (_, i) => bitmap(buf, i * 784, 28, heat));
  s.limit = Math.max(...s.scores.at(-1)) * 1.05;
}
function deskew(s, p) {
  const ratio = ease((p - 0.08) / 0.72),
    k = Math.round(16 * ratio);
  for (const [x, idx] of [
    [145, 0],
    [775, k],
  ]) {
    tile(s.frames[idx], x, 188, 280);
    const shift = s.slope * (4 / 3 - idx / 16) * 109;
    ctx.setLineDash([8, 8]);
    rule(x + 140 - shift, 219, x + 140 + shift, 437, idx ? violet : berry, 3);
    ctx.setLineDash([]);
  }
  center("75%", 600, 289, 69, "accent", 650);
  arrow(487, 713, 356, ratio);
  caption(t("Tilt correction", "校正幅度"), 600, 412);
  caption(t("Original", "原图"), 285);
  caption(k < 16 ? t("Straightening", "校正中") : t("Straightened", "校正后"), 915);
}
function edges(s, p) {
  const { row, col, pixels } = s.edge,
    x = 127,
    y = 187,
    w = 308,
    pitch = w / 28;
  tile(s.frames[16], x, y, w);
  const a = x + (col - 1) * pitch,
    b = y + row * pitch;
  for (const top of [0, 1])
    rule(a + pitch * 3, b + pitch * top, 600, 219 + top * 106, "#c9bbdf", 2);
  highlight(a - 1, b - 2, 3 * pitch + 2, pitch + 4, 4);
  const [left, , right] = pixels,
    value = (right - left) / 2;
  for (let i = 0; i < 3; i++) {
    const u = 600 + 138 * i,
      v = pixels[i];
    box(u, 219, 129, 106, "rgb(" + gray[Math.round(v)].join(",") + ")", 18);
    center(Number(v.toFixed(2)), u + 64.5, 274, 29, v > 135 ? "white" : ink);
    caption([t("Left", "左侧"), t("Center", "中心"), t("Right", "右侧")][i], u + 64.5, 187);
    if (i !== 1 && p > 0.11 + i * 0.09) box(u, 219, 129, 106, berry, 18, 3);
  }
  center(
    "(" + Number(right.toFixed(2)) + " − " + Number(left.toFixed(2)) + ") / 2",
    802,
    382,
    35,
    ink,
    500,
  );
  center(p > 0.42 ? value.toFixed(2) : "?", 802, 467, 74, "accent", 650);
  caption(t("Horizontal gradient", "水平梯度"), 802, 531);
}
function angles(s, p) {
  const j = Math.min(7, Math.floor(p * 8)),
    x = 280,
    y = 349;
  for (let i = 0; i < 8; i++) {
    const a = (i * Math.PI) / 4,
      dx = Math.cos(a),
      dy = -Math.sin(a),
      active = i === j;
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(-a);
    const c = active ? berry : "#c7c6d1";
    rule(41, 0, 124, 0, c, active ? 8 : 4);
    for (const d of [-1, 1]) rule(124, 0, 108, 14 * d, c, active ? 8 : 4);
    ctx.restore();
    center(
      i * 45 + "°",
      x + dx * 164,
      y + dy * 164,
      23,
      active ? berry : soft,
      active ? 700 : 500,
    );
  }
  center(j * 45 + "°", x, y, 25, berry);
  rowOfMaps(s.layers, 565, 214, 560, j);
}
function pooling(s, p) {
  const k = Math.min(35, Math.floor(ease(p / 0.85) * 36));
  const x = 95,
    y = 206,
    w = 266;
  tile(s.layers[0], x, y, w);
  for (let i = 0; i < 36; i++) {
    const cx = x + ((4.5 + 3.8 * (i % 6)) * w) / 28,
      cy = y + ((4.5 + 3.8 * Math.floor(i / 6)) * w) / 28;
    point(cx, cy, 3, i === k ? berry : "#a598bf");
    if (i === k) {
      ctx.beginPath();
      ctx.arc(cx, cy, 26, 0, Math.PI * 2);
      ctx.strokeStyle = berry;
      ctx.lineWidth = 4;
      ctx.stroke();
    }
  }
  arrow(398, 478, 340, p * 1.6);
  grid(s.features[0], 6, 516, 213, 252, k);
  center("× 8", 879, 339, 46, soft);
  center("288", 1044, 340, 81, "accent", 700);
  caption(t("One direction", "一个方向"), 228, 520);
  caption(t("36 values", "36 个数"), 642, 520);
  caption(t("Features", "特征"), 1044, 520);
}
function decode(s, p) {
  const v = M.bytes[0];
  center(v, 226, 335, 126, "accent", 700);
  caption(t("First byte", "第一个字节"), 226, 447);
  arrow(352, 489, 333, p * 3);
  center(
    t("Base 3  ·  lowest power first", "三进制数位  ·  从低位到高位"),
    818,
    215,
    25,
    soft,
    500,
  );
  for (let j = 0; j < 5; j++) {
    const x = 530 + j * 118,
      d = Math.floor(v / 3 ** j) % 3;
    const alpha = ease((p - 0.08 - 0.1 * j) * 6);
    box(x, 263, 104, 104, pale, 22);
    ctx.save();
    ctx.globalAlpha = alpha;
    center(d, x + 52, 317, 54, violet);
    center(sign(d - 1), x + 52, 424, 40, ink);
    ctx.restore();
  }
  caption(t("Five weights", "对应的五个权重"), 818, 493);
}
function posterFeatures(s) {
  for (let i = 0; i < 8; i++)
    grid(s.features[i], 6, 449 + (i % 4) * 79, 267 + Math.floor(i / 4) * 82, 77);
  caption(t("288 edge features", "288 个边缘特征"), 606, 515);
}
