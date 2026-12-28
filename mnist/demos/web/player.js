// The offline player and the exported media draw the same measured values.
const $ = (id) => document.getElementById(id);
const canvas = $("stage"),
  ctx = canvas.getContext("2d");
const W = 1200,
  H = 675,
  M = trace.model;
const starts = [0, 4.2, 9.5, 14, 18.75, 23, 30],
  total = starts.at(-1);
const params = new URLSearchParams(location.search);
let zh = (params.get("lang") || navigator.language).startsWith("zh");
const t = (en, cn) => (zh ? cn : en);
const clamp = (x) => Math.min(1, Math.max(0, x));
const ease = (x) => {
  x = clamp(x);
  return x * x * (3 - 2 * x);
};
const two = (n) => String(n).padStart(2, "0");
const id = (n) => "#" + String(n).padStart(4, "0");
const sign = (n) => (n > 0 ? "+" + n : String(n).replace("-", "−"));
const digits = (s) => Uint8Array.from(atob(s), (x) => x.charCodeAt(0));
const bg = "#fbfbfd",
  ink = "#1d1d1f",
  soft = "#606069",
  line = "#dcdce3",
  violet = "#7341cf",
  berry = "#be295f",
  pale = "#eee9fb";
const gray = ramp([242, 243, 247], [29, 29, 34]);
const heat = ramp([240, 238, 249], [94, 41, 194]);
const featureColors = heat.map((rgb) => "rgb(" + rgb.join(",") + ")");
function ramp(a, b) {
  return Array.from({ length: 256 }, (_, i) =>
    a.map((v, k) => Math.round(v + ((b[k] - v) * i) / 255)),
  );
}
function accent(x, w) {
  const g = ctx.createLinearGradient(x, 0, x + w, 0);
  g.addColorStop(0, "#df6218");
  g.addColorStop(0.46, "#db316d");
  g.addColorStop(1, "#8845dd");
  return g;
}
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
function rule(x, y, u, v, color = line, width = 2) {
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(u, v);
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}
function point(x, y, r, color) {
  ctx.beginPath();
  ctx.arc(x, y, r, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
}
function text(str, x, y, size, color = ink, weight = 600, align = "left") {
  ctx.font =
    weight +
    " " +
    size +
    'px -apple-system, BlinkMacSystemFont, "Helvetica Neue", "PingFang SC", Arial, sans-serif';
  ctx.textAlign = align;
  ctx.textBaseline = "middle";
  const width = ctx.measureText(str).width;
  if (color === "accent") {
    const start = x - (align === "center" ? width / 2 : align === "right" ? width : 0);
    ctx.fillStyle = accent(start, Math.max(width, 1));
  } else ctx.fillStyle = color;
  ctx.fillText(str, x, y);
  return width;
}
const center = (s, x, y, size = 26, color = ink, weight = 600) =>
  text(s, x, y, size, color, weight, "center");
const caption = (s, x, y = 510, color = soft) => center(s, x, y, 25, color, 500);
function arrow(x, u, y, p = 1) {
  const c = accent(x, u - x);
  rule(x, y, u - 2, y, line, 4);
  rule(x, y, x + (u - x - 2) * ease(p), y, c, 4);
  for (const d of [-1, 1]) rule(u - 15, y + d * 13, u, y, p > 0.9 ? violet : soft, 4);
}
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
function tile(image, x, y, w, r = 24) {
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.beginPath();
  ctx.roundRect(x, y, w, w, r);
  ctx.clip();
  ctx.drawImage(image, x, y, w, w);
  ctx.restore();
}
function grid(values, n, x, y, w, active = -1) {
  const cell = w / n;
  values.forEach((v, i) => {
    const a = x + (i % n) * cell,
      b = y + Math.floor(i / n) * cell;
    box(a + 2, b + 2, cell - 4, cell - 4, featureColors[Math.round(clamp(v) * 255)], cell * 0.14);
    if (i === active) box(a, b, cell, cell, berry, cell * 0.17, 4);
  });
}
function highlight(x, y, w, h = w, r = 8) {
  box(x, y, w, h, "white", r, 8);
  box(x, y, w, h, berry, r, 4);
}
function rowOfMaps(images, x, y, width, active = -1) {
  const cell = width / 4;
  images.forEach((img, i) => {
    const a = x + (i % 4) * cell,
      b = y + Math.floor(i / 4) * cell;
    tile(img, a + 5, b + 5, cell - 10, 13);
    if (i === active) highlight(a + 3, b + 3, cell - 6, cell - 6, 15);
  });
}
/*SCENES*/
let sample = firstSample,
  time = 0,
  playing = false,
  speed = 1,
  last = 0,
  current = -1;
function scores(s, p) {
  const k = Math.round(ease(p / 0.55) * 48),
    vals = s.scores[k],
    done = k === 48;
  const winner = s.pred,
    hit = winner === s.label;
  const base = s.positiveOnly ? 165 : 410,
    scale = (s.positiveOnly ? 475 : 221) / s.limit;
  const top = 197,
    dy = 35;
  rule(base, top - 15, base, top + 9 * dy + 15);
  for (let j = 0; j < 10; j++) {
    const y = top + j * dy,
      end = base + vals[j] * scale,
      selected = done && j === winner;
    const c = selected ? violet : soft;
    text(j, 99, y, 23, selected ? c : ink, 600, "right");
    if (selected) point(118, y, 5, violet);
    const width = Math.abs(end - base);
    box(
      Math.min(base, end),
      y - 8,
      Math.max(0.5, width),
      16,
      selected ? accent(base, end - base) : "#b6c8df",
      6,
    );
    text(vals[j].toFixed(2), 745, y, 22, selected ? c : ink, selected ? 700 : 500, "right");
  }
  if (!done) {
    tile(s.input, 855, 213, 218);
    caption(
      (s.positiveOnly ? 6 * k : k) +
        " / " +
        (s.positiveOnly ? 288 : 48) +
        t(" features", " 个特征"),
      964,
      483,
    );
  } else {
    center(t("Prediction", "预测结果"), 965, 226, 26, soft);
    center(winner, 965, 362, 226, "accent", 700);
    center(
      hit ? t("Correct", "预测正确") : t("True digit  ", "真实数字  ") + s.label,
      965,
      505,
      28,
      hit ? violet : berry,
    );
  }
}
function indexAt(seconds) {
  return Math.min(
    5,
    starts.findLastIndex((x) => x <= seconds),
  );
}
function surface() {
  ctx.setTransform(canvas.width / W, 0, 0, canvas.height / H, 0, 0);
  ctx.lineCap = "round";
  box(0, 0, W, H, bg);
}
function header(s, k) {
  text("MNIST", 54, 48, 26, "accent", 750);
  rule(164, 36, 164, 58);
  text(badge(), 184, 48, 22, soft, 500);
  text(t("Sample ", "样本 ") + id(s.id), k === null ? 1146 : 1000, 48, 21, soft, 500, "right");
  if (k !== null) text(two(k + 1) + " / 06", 1146, 48, 22, ink, 600, "right");
}
function frame(seconds) {
  const s = trace.examples[sample],
    k = indexAt(seconds);
  cache(s);
  surface();
  header(s, k);
  const p = clamp((seconds - starts[k]) / (starts[k + 1] - starts[k]));
  const [a, b] = headings()[k];
  const w = text(a, 52, 124, 54, ink, 650);
  text(b, 52 + w, 124, 54, "accent", 650);
  scenes[k](s, p);
  center(subs()[k], 600, 588, 28, ink, 500);
  for (let i = 0; i < 6; i++) {
    const x = 54 + i * 184;
    box(x, 634, 172, 6, line, 3);
    if (i <= k) box(x, 634, 172 * (i === k ? p : 1), 6, accent(x, 172), 3);
  }
}
const accuracy = () => (100 * M.accuracy).toFixed(2) + "%";
function poster() {
  const s = trace.examples[firstSample];
  cache(s);
  surface();
  header(s, null);
  const width = text(t("From pixels ", "从像素"), 54, 136, 57, ink, 650);
  const title = t("to a prediction", "到预测结果");
  text(title, 54 + width, 136, 57, "accent", 650);
  tile(s.input, 76, 227, 234);
  caption(t("28 × 28 pixels", "28 × 28 个像素"), 193, 515);
  arrow(344, 420, 345);
  posterFeatures(s);
  arrow(775, 850, 345);
  center(s.pred, 1000, 354, 246, "accent", 700);
  caption(t("Highest score", "分数最高的数字"), 1000, 515);
  rule(54, 577, 1146, 577);
  text(
    t("MNIST test set   ·   10,000 digits", "MNIST 测试集   ·   10,000 张图"),
    54,
    623,
    24,
    soft,
    500,
  );
  text(accuracy() + t(" accuracy", " 准确率"), 1146, 623, 28, ink, 600, "right");
}
function names() {
  return headings().map((parts) => parts.join(""));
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
    b.onclick = () => {
      sampleSelect(i);
      if (time === total) go(0);
    };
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
  if ((e.clientY - r.top) / r.height > 0.91)
    jump(Math.floor((((e.clientX - r.left) * W) / r.width - 48) / 184));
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
