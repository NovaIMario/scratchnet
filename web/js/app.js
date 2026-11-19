import { loadNet, forward } from './net.js';

const $ = (s) => document.querySelector(s);
const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
let net = null, model = null;

// ---------- theme ----------
$('#theme-toggle').addEventListener('click', () => {
  const dark = document.documentElement.dataset.theme ? document.documentElement.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  document.documentElement.dataset.theme = dark ? 'light' : 'dark';
  try { localStorage.setItem('theme', dark ? 'light' : 'dark'); } catch (e) {}
  if (model) renderStatic();
});

// ---------- drawing pad ----------
const pad = $('#pad');
const pg = pad.getContext('2d');
let drawing = false, last = null, dirty = false;

function padPos(e) {
  const r = pad.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * pad.width, ((e.clientY - r.top) / r.height) * pad.height];
}
function stroke(a, b) {
  pg.strokeStyle = '#000';
  pg.lineWidth = 20;
  pg.lineCap = 'round';
  pg.lineJoin = 'round';
  pg.beginPath(); pg.moveTo(...a); pg.lineTo(...b); pg.stroke();
}
pad.addEventListener('pointerdown', (e) => {
  pad.setPointerCapture(e.pointerId);
  drawing = true; last = padPos(e);
  stroke(last, last);
  $('#pad-hint').hidden = true;
  schedule();
});
pad.addEventListener('pointermove', (e) => {
  if (!drawing) return;
  const p = padPos(e);
  stroke(last, p); last = p;
  schedule();
});
const stop = () => { drawing = false; schedule(); };
pad.addEventListener('pointerup', stop);
pad.addEventListener('pointercancel', stop);

$('#clear').addEventListener('click', () => {
  pg.clearRect(0, 0, pad.width, pad.height);
  $('#pad-hint').hidden = false;
  showResult(null);
});

function schedule() {
  if (dirty) return;
  dirty = true;
  requestAnimationFrame(() => { dirty = false; predict(); });
}

// Turn the drawing into a 28x28 MNIST-style image: crop to the ink, scale the longer side to
// 20 px, then place it so the centre of mass is at the centre of the 28x28 frame.
function preprocess() {
  const { data } = pg.getImageData(0, 0, pad.width, pad.height);
  let minX = Infinity, minY = Infinity, maxX = -1, maxY = -1;
  for (let y = 0; y < pad.height; y++) for (let x = 0; x < pad.width; x++) {
    if (data[(y * pad.width + x) * 4 + 3] > 20) {
      if (x < minX) minX = x; if (x > maxX) maxX = x;
      if (y < minY) minY = y; if (y > maxY) maxY = y;
    }
  }
  if (maxX < 0) return null;
  const w = maxX - minX + 1, h = maxY - minY + 1;
  const s = 20 / Math.max(w, h);
  const tmp = document.createElement('canvas');
  tmp.width = tmp.height = 28;
  const tg = tmp.getContext('2d');
  tg.imageSmoothingEnabled = true;
  tg.imageSmoothingQuality = 'high';
  tg.drawImage(pad, minX, minY, w, h, (28 - w * s) / 2, (28 - h * s) / 2, w * s, h * s);
  const a = tg.getImageData(0, 0, 28, 28).data;
  const img = new Float32Array(784);
  let m = 0, cx = 0, cy = 0;
  for (let i = 0; i < 784; i++) {
    const v = a[i * 4 + 3] / 255;
    img[i] = v; m += v; cx += v * (i % 28); cy += v * Math.floor(i / 28);
  }
  const dx = Math.round(13.5 - cx / m), dy = Math.round(13.5 - cy / m);
  const out = new Float32Array(784);
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    const sx = x - dx, sy = y - dy;
    if (sx >= 0 && sx < 28 && sy >= 0 && sy < 28) out[y * 28 + x] = img[sy * 28 + sx];
  }
  return out;
}

function predict() {
  if (!net) return;
  const x = preprocess();
  showResult(x);
}

function paintGray(canvas, arr, w, h, scale = null) {
  const g = canvas.getContext('2d');
  const im = g.createImageData(w, h);
  let max = scale ?? 0;
  if (scale == null) for (const v of arr) if (v > max) max = v;
  max = max || 1;
  for (let i = 0; i < w * h; i++) {
    const v = Math.max(0, Math.min(255, Math.round((arr[i] / max) * 255)));
    im.data[i * 4] = im.data[i * 4 + 1] = im.data[i * 4 + 2] = v;
    im.data[i * 4 + 3] = 255;
  }
  g.putImageData(im, 0, 0);
}

function buildMaps(host, n, size) {
  host.innerHTML = '';
  for (let i = 0; i < n; i++) {
    const c = document.createElement('canvas');
    c.width = c.height = size;
    c.className = 'pix';
    host.append(c);
  }
}

function showResult(x) {
  const bars = $('#bars');
  if (!x) {
    $('#big').textContent = '?';
    $('#conf').textContent = 'Draw something';
    for (const el of bars.querySelectorAll('.fill')) el.style.width = '0%';
    for (const el of bars.querySelectorAll('.pct')) el.textContent = '';
    for (const el of bars.querySelectorAll('.bar-row')) el.classList.remove('top');
    paintGray($('#input28'), new Float32Array(784), 28, 28, 1);
    for (const c of document.querySelectorAll('#maps1 canvas, #maps2 canvas')) c.getContext('2d').clearRect(0, 0, c.width, c.height);
    return;
  }
  const { probs, maps } = forward(net, x);
  const top = probs.indexOf(Math.max(...probs));
  $('#big').textContent = top;
  const p = probs[top];
  $('#conf').textContent = p > 0.9 ? `${Math.min(99.9, p * 100).toFixed(1)}% sure` : p > 0.6 ? `${(p * 100).toFixed(0)}% sure, fairly confident` : `${(p * 100).toFixed(0)}% sure, unsure`;
  probs.forEach((v, d) => {
    const row = bars.children[d];
    row.classList.toggle('top', d === top);
    row.querySelector('.fill').style.width = `${(v * 100).toFixed(1)}%`;
    row.querySelector('.pct').textContent = v >= 0.999 ? '>99.9%' : v >= 0.001 ? `${(v * 100).toFixed(1)}%` : '<0.1%';
    row.setAttribute('aria-label', `${d}: ${(v * 100).toFixed(1)}%`);
  });
  paintGray($('#input28'), x, 28, 28, 1);
  [[maps[0], '#maps1'], [maps[1], '#maps2']].forEach(([m, sel]) => {
    const cs = document.querySelectorAll(`${sel} canvas`);
    const per = m.H * m.W;
    let max = 0;
    for (const v of m.data) if (v > max) max = v;
    cs.forEach((c, k) => paintGray(c, m.data.subarray(k * per, (k + 1) * per), m.W, m.H, max));
  });
}

// Show one of the test-set mistakes on the pad, scaled up.
function showSample() {
  const ms = model.mistakes;
  const s = ms[Math.floor(Math.random() * ms.length)];
  const bytes = Uint8Array.from(atob(s.img), (c) => c.charCodeAt(0));
  const tmp = document.createElement('canvas');
  tmp.width = tmp.height = 28;
  const tg = tmp.getContext('2d');
  const im = tg.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { im.data[i * 4 + 3] = bytes[i]; }
  tg.putImageData(im, 0, 0);
  pg.clearRect(0, 0, pad.width, pad.height);
  pg.imageSmoothingEnabled = true;
  pg.drawImage(tmp, 0, 0, pad.width, pad.height);
  $('#pad-hint').hidden = true;
  predict();
  $('#conf').textContent += ` (test image labelled ${s.label})`;
}
$('#sample').addEventListener('click', () => model && showSample());

// ---------- static sections ----------
function lineChart(host, series, { yFmt, min, max }) {
  const W = 320, H = 170, L = 44, R = 10, T = 10, B = 24;
  const n = series[0].values.length;
  const x = (i) => L + (n === 1 ? 0 : (i / (n - 1)) * (W - L - R));
  const y = (v) => T + ((max - v) / (max - min)) * (H - T - B);
  const ticks = 4;
  let svg = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${host.id.replace('-', ' ')}">`;
  for (let k = 0; k <= ticks; k++) {
    const v = min + ((max - min) * k) / ticks;
    svg += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="var(--grid)"/>`;
    svg += `<text x="${L - 6}" y="${y(v) + 4}" text-anchor="end" class="tick">${yFmt(v)}</text>`;
  }
  for (let i = 0; i < n; i++) svg += `<text x="${x(i)}" y="${H - 6}" text-anchor="middle" class="tick">${i + 1}</text>`;
  for (const s of series) {
    svg += `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${s.values.map((v, i) => `${x(i)},${y(v)}`).join(' ')}"/>`;
    s.values.forEach((v, i) => {
      svg += `<circle cx="${x(i)}" cy="${y(v)}" r="4" fill="${s.color}" stroke="var(--surface)" stroke-width="2"><title>${s.name}, epoch ${i + 1}: ${yFmt(v, true)}</title></circle>`;
    });
  }
  host.innerHTML = svg + '</svg>';
}

function renderStatic() {
  const h = model.history;
  const accMin = Math.floor(Math.min(...h.map((e) => Math.min(e.train_acc, e.val_acc))) * 100) / 100;
  lineChart($('#loss-chart'), [
    { name: 'Training', color: css('--series-1'), values: h.map((e) => e.train_loss) },
    { name: 'Validation', color: css('--series-2'), values: h.map((e) => e.val_loss) },
  ], { min: 0, max: Math.ceil(Math.max(...h.map((e) => Math.max(e.train_loss, e.val_loss))) * 10) / 10, yFmt: (v, exact) => v.toFixed(exact ? 4 : 2) });
  lineChart($('#acc-chart'), [
    { name: 'Training', color: css('--series-1'), values: h.map((e) => e.train_acc) },
    { name: 'Validation', color: css('--series-2'), values: h.map((e) => e.val_acc) },
  ], { min: accMin, max: 1, yFmt: (v, exact) => `${(v * 100).toFixed(exact ? 2 : 1)}%` });

  // Confusion matrix: off-diagonal cells shaded by count on a single-hue ramp.
  const cm = model.test.confusion;
  let maxOff = 1;
  cm.forEach((r, i) => r.forEach((v, j) => { if (i !== j) maxOff = Math.max(maxOff, v); }));
  const ramp = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95'];
  let html = '<table><caption class="sr-only">Confusion matrix: rows are true digits, columns are predictions</caption><thead><tr><th scope="col"><span class="corner">true ↓ / said →</span></th>';
  for (let j = 0; j < 10; j++) html += `<th scope="col">${j}</th>`;
  html += '</tr></thead><tbody>';
  cm.forEach((row, i) => {
    html += `<tr><th scope="row">${i}</th>`;
    row.forEach((v, j) => {
      if (i === j) { html += `<td class="diag" title="${v} ${i}s classified correctly">${v}</td>`; return; }
      if (!v) { html += '<td></td>'; return; }
      const k = Math.min(ramp.length - 1, Math.floor((v / maxOff) * ramp.length));
      html += `<td style="background:${ramp[k]};color:${k >= 3 ? '#fff' : '#0b0b0b'}" title="${v} ${i}s read as ${j}">${v}</td>`;
    });
    html += '</tr>';
  });
  $('#confusion').innerHTML = html + '</tbody></table>';
}

function renderGallery() {
  const g = $('#gallery');
  g.innerHTML = '';
  for (const m of model.mistakes) {
    const fig = document.createElement('figure');
    const c = document.createElement('canvas');
    c.width = c.height = 28;
    c.className = 'pix';
    const bytes = Uint8Array.from(atob(m.img), (ch) => ch.charCodeAt(0));
    paintGray(c, Float32Array.from(bytes), 28, 28, 255);
    fig.append(c);
    const cap = document.createElement('figcaption');
    cap.innerHTML = `<b>${m.label}</b> read as <b>${m.pred}</b><span>${m.conf >= 0.995 ? ">99%" : Math.round(m.conf * 100) + "%"}</span>`;
    fig.append(cap);
    g.append(fig);
  }
}

async function init() {
  $('#bars').innerHTML = Array.from({ length: 10 }, (_, d) =>
    `<div class="bar-row" role="listitem"><span class="dig">${d}</span><span class="track"><span class="fill"></span></span><span class="pct"></span></div>`).join('');
  buildMaps($('#maps1'), 8, 28);
  buildMaps($('#maps2'), 16, 14);
  model = await (await fetch('model.json')).json();
  net = loadNet(model);
  const acc = model.test.accuracy;
  $('#headline-acc').textContent = `Test accuracy: ${(acc * 100).toFixed(2)}% (${Math.round((1 - acc) * model.test.n)} mistakes on 10,000 unseen images), with ${model.params.toLocaleString('en-GB')} parameters.`;
  const h = model.history;
  $('#train-note').textContent = `${model.config.epochs} passes over 55,000 images in ${Math.round(h.at(-1).seconds / 60)} minutes on a laptop CPU. Training accuracy sits below validation accuracy because the training images are randomly distorted and dropout is switched on during training.`;
  renderStatic();
  renderGallery();
  showResult(null);
}

init().catch((e) => { console.error(e); $('#headline-acc').textContent = 'Could not load the model.'; });
