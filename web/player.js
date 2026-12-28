// The canvas, the GIF and the video all use this renderer and the same recorded tensors.
const $ = (id) => document.getElementById(id);
const canvas = $("stage"),
  ctx = canvas.getContext("2d");
const W = 1200,
  H = 650,
  M = trace.model;
const bg = "#09151f",
  panel = "#102635",
  line = "#29404c",
  ink = "#f2f7f4",
  soft = "#a0bac4";
const mint = "#63efbf",
  orange = "#ffc173",
  blue = "#7cb5ef",
  coral = "#ff987c";
const starts = [0, 3.8, 8, 13.2, 19.8, 24, 30],
  total = starts.at(-1);
let zh = (new URLSearchParams(location.search).get("lang") || navigator.language).startsWith("zh");
/*SCENES*/
let sample = firstSample,
  time = 0,
  playing = false,
  speed = 1,
  last = 0,
  current = -1;
const t = (en, cn) => (zh ? cn : en);
const clamp = (x) => Math.min(1, Math.max(0, x));
const ease = (x) => {
  x = clamp(x);
  return x * x * (3 - 2 * x);
};
const sign = (n) => (n > 0 ? "+" + n : String(n).replace("-", "−"));
const two = (n) => String(n).padStart(2, "0");
const id = (n) => "#" + String(n).padStart(4, "0");
const digits = (s) => Uint8Array.from(atob(s), (x) => x.charCodeAt(0));
function box(x, y, w, h, color, r = 0, stroke = 0) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  if (stroke) {
    ctx.lineWidth = stroke;
    ctx.strokeStyle = color;
    ctx.stroke();
  } else {
    ctx.fillStyle = color;
    ctx.fill();
  }
}
function rule(x, y, u, v, color = line, width = 1) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(u, v);
  ctx.stroke();
}
function text(s, x, y, size, color = ink, weight = 500, align = "left", mono = false, max = 1120) {
  const fonts = mono
    ? "Menlo,Consolas,monospace"
    : '"Helvetica Neue",Arial,"PingFang SC",sans-serif';
  ctx.font = weight + " " + size + "px " + fonts;
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  ctx.fillStyle = color;
  ctx.fillText(s, x, y, max);
}
const label = (s, x, y, color = soft, size = 19) => text(s, x, y, size, color, 550, "center", true);
const center = (s, x, y, size, color = ink) => text(s, x, y, size, color, 600, "center");
function point(x, y, r, color) {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fill();
}
function arrow(x, u, y, p, color = mint) {
  rule(x, y, u, y, line, 2);
  rule(u - 10, y - 7, u, y, soft, 2);
  rule(u - 10, y + 7, u, y, soft, 2);
  point(x + (u - x - 10) * p, y, 5, color);
}
function corners(x, y, s, color) {
  for (const a of [0, 1])
    for (const b of [0, 1]) {
      let u = x + a * s,
        v = y + b * s;
      rule(u, v, u + (1 - 2 * a) * 16, v, color, 3);
      rule(u, v, u, v + (1 - 2 * b) * 16, color, 3);
    }
}
function blend(a, b, f) {
  return a.map((v, i) => Math.round(v + (b[i] - v) * f));
}
const dark = [15, 35, 48],
  green = [91, 239, 188],
  cream = [246, 251, 227],
  gold = [255, 176, 99];
const heat = Array.from({ length: 256 }, (_, i) =>
  i < 170 ? blend(dark, green, i / 170) : blend(green, cream, (i - 170) / 85),
);
const gray = Array.from({ length: 256 }, (_, i) => blend(dark, [242, 249, 247], i / 255));
const colors = (palette) => palette.map((v) => "rgb(" + v.join(",") + ")");
const thermal = colors(heat),
  signed = colors(
    Array.from({ length: 15 }, (_, i) =>
      blend([27, 53, 66], i >= 7 ? green : gold, Math.abs(i - 7) / 7),
    ),
  );
const blueScale = colors(
  Array.from({ length: 256 }, (_, i) => blend(dark, [149, 198, 253], i / 255)),
);
function bitmap(buf, offset, n, palette) {
  const c = document.createElement("canvas");
  c.width = c.height = n;
  const g = c.getContext("2d"),
    d = g.createImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    const v = palette[buf[offset + i]];
    d.data[4 * i] = v[0];
    d.data[4 * i + 1] = v[1];
    d.data[4 * i + 2] = v[2];
    d.data[4 * i + 3] = 255;
  }
  g.putImageData(d, 0, 0);
  return c;
}
function tile(image, x, y, w) {
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(image, x, y, w, w);
}
function maps(s, level, x, y, w, active = -1, row = 0, col = 0) {
  for (let j = 0; j < 8; j++) {
    const im = s.layers[level][j],
      a = x + (j % 4) * (w + 9),
      b = y + Math.floor(j / 4) * (w + 9);
    tile(im, a, b, w);
    if (active === j) {
      box(a - 3, b - 3, w + 6, w + 6, orange, 3, 3);
      let k = w / im.width;
      const X = a + (col + 0.5) * k,
        Y = b + (row + 0.5) * k;
      point(X, Y, 7, bg);
      point(X, Y, 4, orange);
    }
  }
}
function scores(s, p) {
  const k = Math.min(48, Math.floor(p * 82)),
    v = s.scores[k],
    done = k === 48;
  const correct = s.pred === s.label,
    color = correct ? mint : coral;
  tile(s.input, 70, 195, 142);
  corners(66, 191, 150, soft);
  arrow(239, 310, 267, (p * 3) % 1);
  center(done ? s.pred : "?", 387, 274, 144, done ? color : soft);
  label(t("LABEL ", "标签 ") + s.label, 141, 380, soft);
  label("f(X)", 385, 380, ink);
  const axis = s.positiveOnly ? 530 : 815;
  rule(axis, 181, axis, 542, line, 2);
  for (let j = 0; j < 10; j++) {
    const y = 197 + j * 36,
      d = (v[j] * (s.positiveOnly ? 535 : 239)) / s.limit,
      hit = done && j === s.pred;
    const c = hit ? color : v[j] >= 0 ? blue : "#65829a";
    label(j, 475, y, hit ? color : ink, 21);
    box(Math.min(axis, axis + d), y - 10, Math.max(0.3, Math.abs(d)), 20, c, 3);
    text(
      v[j].toFixed(1),
      axis + d + (d >= 0 ? 10 : -10),
      y,
      18,
      hit ? color : ink,
      500,
      d >= 0 ? "left" : "right",
      true,
    );
  }
  label("0", axis, 558, soft, 16);
  if (done) {
    center(
      correct ? t("Correct prediction", "预测正确") : t("Wrong prediction", "预测错误"),
      260,
      466,
      28,
      color,
    );
    label("argmax → " + s.pred, 260, 512, ink, 21);
  } else {
    label(groups() + two(k) + " / 48", 260, 462, mint);
    for (let i = 0; i < 48; i++) box(68 + i * 8, 496, 6, 16, i < k ? mint : line, 1);
  }
}
function indexAt(seconds) {
  return Math.min(
    5,
    starts.findLastIndex((x) => x <= seconds),
  );
}
function frame(seconds) {
  const s = trace.examples[sample],
    k = indexAt(seconds);
  cache(s);
  const p = clamp((seconds - starts[k]) / (starts[k + 1] - starts[k]));
  ctx.setTransform(canvas.width / W, 0, 0, canvas.height / H, 0, 0);
  box(0, 0, W, H, bg);
  for (let i = 0; i < 9; i++)
    box(
      44 + (i % 3) * 9,
      28 + Math.floor(i / 3) * 9,
      7,
      7,
      [0, 1, 2, 5, 7].includes(i) ? mint : line,
      1,
    );
  text("MNIST UNDER 1KB", 84, 42, 19, mint, 650, "left", true);
  text(badge(), 295, 42, 19, soft, 500, "left", true);
  text(t("TEST ", "样本 ") + id(s.id), 1153, 42, 19, soft, 500, "right", true);
  text(names()[k], 42, 94, 43, ink, 650);
  text(subs()[k], 45, 142, 22, soft, 450);
  scenes[k](s, p);
  for (let i = 0; i < 6; i++) {
    const x = 45 + i * 187;
    box(x, 582, 175, 3, line);
    if (i <= k) box(x, 582, 175 * (i === k ? p : 1), 3, mint);
    text("0" + (i + 1), x, 613, 17, i === k ? mint : soft, 500, "left", true);
    text(steps()[i], x + 34, 612, 20, i === k ? ink : soft, 600);
  }
}

function refresh() {
  frame(time);
  const k = indexAt(time);
  if (current !== k) {
    current = k;
    $("topic").textContent = names()[k];
    const s = trace.examples[sample];
    $("description").textContent = subs()[k];
    $("note").textContent =
      details()[k] +
      (k === 5
        ? t(
            " Label " + s.label + " · prediction " + s.pred + ".",
            " 真实标签 " + s.label + "，预测 " + s.pred + "。",
          )
        : "");
    $("code").textContent = code[k];
    canvas.setAttribute("aria-label", names()[k] + ", " + id(s.id));
    [...$("jumps").children].forEach((b, i) => b.setAttribute("aria-pressed", String(i === k)));
  }
  $("clock").textContent = "0:" + two(Math.floor(time)) + " / 0:30";
  $("seek").value = time;
}
function toggle(value) {
  playing = value;
  $("play").textContent = playing
    ? t("Pause", "暂停")
    : time === total
      ? t("Replay", "重播")
      : t("Play", "播放");
  last = performance.now();
}
function go(value, run = false) {
  time = Math.min(total, Math.max(0, value));
  toggle(run);
  refresh();
}
function jump(i) {
  go(starts[Math.max(0, Math.min(5, i))], playing);
}
function sampleSelect(n) {
  sample = n;
  current = -1;
  [...$("samples").querySelectorAll("button")].forEach((b, i) =>
    b.setAttribute("aria-pressed", String(i === sample)),
  );
  refresh();
}
function initUI() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  document.title = intro() + " · MNIST";
  $("credit").textContent = t("Inspired by Jiayi Weng’s ", "灵感来自 Jiayi Weng 的文章 ");
  $("title").textContent = intro();
  $("lang").textContent = t("中文", "English");
  $("restart").setAttribute("aria-label", t("Restart", "从头播放"));
  $("seek").setAttribute("aria-label", t("Animation time", "播放进度"));
  $("speed").setAttribute("aria-label", t("Speed", "播放速度"));
  $("jumps").setAttribute("aria-label", t("Jump to step", "选择步骤"));
  $("jumps").replaceChildren();
  $("samples").replaceChildren();
  trace.examples.forEach((s, i) => {
    if (i === 0 || i === 10) {
      const label = document.createElement("span");
      label.textContent = i === 0 ? t("Test digit", "测试数字") : t("Errors", "错例");
      $("samples").append(label);
    }
    const b = document.createElement("button");
    b.textContent = i < 10 ? s.label : id(s.id);
    b.title = t("Test ", "测试集 ") + id(s.id);
    if (i > 9) b.className = "wrong";
    b.onclick = () => sampleSelect(i);
    $("samples").append(b);
  });
  steps().forEach((name, i) => {
    const b = document.createElement("button");
    b.textContent = i + 1 + " · " + name;
    b.onclick = () => jump(i);
    $("jumps").append(b);
  });
  sampleSelect(sample);
  toggle(playing);
}
$("lang").onclick = () => {
  zh = !zh;
  initUI();
};
$("play").onclick = () => go(time === total ? 0 : time, !playing);
$("restart").onclick = () => go(0, true);
$("seek").oninput = (e) => go(+e.target.value);
$("speed").onchange = (e) => {
  speed = +e.target.value;
};
canvas.onclick = (e) => {
  const r = canvas.getBoundingClientRect();
  if ((e.clientY - r.top) / r.height > 0.88)
    jump(Math.floor((((e.clientX - r.left) * W) / r.width - 45) / 187));
};
document.addEventListener("keydown", (e) => {
  if (e.target.matches("button,select,input") || e.ctrlKey || e.altKey || e.metaKey) return;
  if (e.code === "Space") {
    e.preventDefault();
    $("play").click();
  }
  if (e.key === "ArrowRight") jump(current + 1);
  if (e.key === "ArrowLeft") jump(current - 1);
});
function animate(now) {
  if (playing) {
    time = Math.min(total, time + (Math.max(0, Math.min(100, now - last)) * speed) / 1000);
    if (time === total) toggle(false);
    refresh();
  }
  last = now;
  requestAnimationFrame(animate);
}
const rendering = new URLSearchParams(location.search).has("render");
initUI();
if (!rendering) {
  toggle(!matchMedia("(prefers-reduced-motion: reduce)").matches);
  requestAnimationFrame(animate);
}
