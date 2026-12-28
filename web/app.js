const $ = id => document.getElementById(id);
const classify = buildClassifier(data);
const argmax = a => a.indexOf(Math.max(...a));
const pixels = sample => Uint8Array.from(atob(sample.data), c => c.charCodeAt(0));
const pad = $('pad'), ctx = pad.getContext('2d');
const entries = [
  ['tiny154','频谱版 154','154 B'], ['tiny154_v1','原版 154','154 B'], ['tiny103','极简 103','103 B'],
  ['packed','Fisher 压缩版','52.9 KiB'], ['fisher','Fisher 完整版','272.7 KiB']
];
let active = null, drawing = false, historyStack = [];
let last;
for (const [key,name,size] of entries) {
  const row = $('results').insertRow();
  for (const value of [name,size,scores[key],'–']) row.insertCell().textContent=value;
  row.lastChild.id=key;
}

function render(canvas, x, dark=false) {
  const tile = document.createElement('canvas');
  tile.width = tile.height = 28;
  const g = tile.getContext('2d'), frame = g.createImageData(28,28);
  const rgb = dark ? [16,54,46] : [238,255,242];
  for (let i=0; i<784; i++) frame.data.set([...rgb,x[i]],4*i);
  g.putImageData(frame,0,0);
  const c = canvas.getContext('2d');
  c.clearRect(0,0,canvas.width,canvas.height);
  c.imageSmoothingEnabled = canvas !== pad;
  c.drawImage(tile,0,0,canvas.width,canvas.height);
}

function show(x) {
  const pred = x ? classify(x) : null;
  const top = pred ? argmax(pred.tiny154) : -1;
  $('pred').textContent = top<0 ? '–' : top;
  $('pred').classList.toggle('bad',!!active && top!==active.label);
  $('description').textContent = active
    ? '真实标签 ' + active.label + '　' + (top===active.label ? '识别正确' : '识别错误')
    : x ? '手写输入 · 28 × 28' : '等待输入';
  $('sampleName').textContent = active ? '测试样本 #' + active.id : x ? '你的手写数字' : '空白画布';
  $('hint').textContent = active ? '直接落笔可替换样本' : '松开即识别，可继续补笔';
  $('tip').hidden = !!x;
  $('undo').disabled = !historyStack.length;
  $('clear').disabled = !x;
  render($('mini'), x || new Uint8Array(784));
  for (const [key] of entries) {
    const digit=pred ? argmax(pred[key]) : '–';
    $(key).textContent=digit;
    $(key).className=active ? digit===active.label ? 'right' : 'wrong' : '';
  }
  const chart=$('chart'), values=pred ? pred.tiny154 : new Float32Array(10);
  chart.replaceChildren();
  const low=Math.min(0,...values), span=Math.max(0,...values)-low || 1;
  values.forEach((v,i) => {
    const bar=document.createElement('div'), rect=document.createElement('i');
    bar.className='bar'+(i===top?' best':'');
    bar.title=i+'  '+v.toFixed(4);
    const wrap=document.createElement('div'), axis=document.createElement('b');
    wrap.className='bars';
    axis.style.bottom=(-low/span*100)+'%';
    rect.style.bottom=((Math.min(0,v)-low)/span*100)+'%';
    rect.style.height=(Math.abs(v)/span*100)+'%';
    wrap.append(axis,rect);
    bar.append(wrap,String(i));
    chart.append(bar);
  });
  document.querySelectorAll('.tile').forEach(button =>
    button.setAttribute('aria-pressed',String(!!active && button.dataset.id===String(active.id))));
}

// Match the MNIST convention: fit into 20x20 and center by ink mass in 28x28.
function prepare() {
  const n=pad.width, rgba=ctx.getImageData(0,0,n,n).data;
  let l=n,t=n,r=0,b=0,s=0,sx=0,sy=0;
  for(let i=0;i<n*n;i++){
    const a=rgba[4*i+3];
    if(!a) continue;
    const x=i%n, y=Math.floor(i/n);
    l=Math.min(l,x); r=Math.max(r,x); t=Math.min(t,y); b=Math.max(b,y);
    s+=a; sx+=a*(x+.5); sy+=a*(y+.5);
  }
  if(!s) return null;
  const scale=20/Math.max(r-l+1,b-t+1);
  const tile=document.createElement('canvas');
  tile.width=tile.height=28;
  const g=tile.getContext('2d');
  g.imageSmoothingQuality='high';
  g.drawImage(pad,14-scale*sx/s,14-scale*sy/s,n*scale,n*scale);
  const out=g.getImageData(0,0,28,28).data;
  return Uint8Array.from({length:784},(_,i)=>out[4*i+3]);
}
function clearPad() {
  active=null; historyStack=[];
  ctx.clearRect(0,0,pad.width,pad.height);
  show(null);
}
function pick(sample) {
  historyStack=[];
  active=sample;
  const x=pixels(sample);
  render(pad,x);
  show(x);
}
function strip(errors) {
  $('normal').setAttribute('aria-pressed',String(!errors));
  $('errors').setAttribute('aria-pressed',String(errors));
  $('strip').replaceChildren();
  const group=samples.slice(errors?10:0,errors?20:10);
  for (const sample of group) {
    const btn=document.createElement('button'), thumb=document.createElement('canvas');
    btn.className='tile';
    btn.dataset.id=sample.id;
    btn.setAttribute('aria-label','样本 #'+sample.id+'，真实标签 '+sample.label);
    btn.title=btn.getAttribute('aria-label');
    thumb.width=thumb.height=56;
    render(thumb,pixels(sample),true);
    btn.append(thumb);
    btn.onclick=()=>pick(sample);
    $('strip').append(btn);
  }
  pick(group[errors?0:7]);
}
function point(e) {
  const r=pad.getBoundingClientRect();
  return [(e.clientX-r.left)*pad.width/r.width,(e.clientY-r.top)*pad.height/r.height];
}
function move(e) {
  if(!drawing || !e.isPrimary) return;
  const next=point(e);
  ctx.strokeStyle='#eefff2'; ctx.lineCap='round'; ctx.lineWidth=44;
  ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(...next); ctx.stroke();
  last=next;
}
pad.onpointerdown=e=>{
  if(!e.isPrimary || e.button!==0) return;
  if(active) clearPad();
  historyStack.push(ctx.getImageData(0,0,pad.width,pad.height));
  if(historyStack.length>24) historyStack.shift();
  $('tip').hidden=true;
  pad.setPointerCapture(e.pointerId);
  drawing=true; last=point(e); move(e);
};
pad.onpointermove=move;
pad.onpointerup=pad.onpointercancel=pad.onlostpointercapture=e=>{
  if(!drawing || !e.isPrimary) return;
  drawing=false;
  show(prepare());
};
$('clear').onclick=clearPad;
$('undo').onclick=()=>{
  if (!historyStack.length) return;
  ctx.putImageData(historyStack.pop(),0,0);
  show(prepare());
};
$('normal').onclick=()=>strip(false);
$('errors').onclick=()=>strip(true);
strip(false);
