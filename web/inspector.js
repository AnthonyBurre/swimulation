// Swimmer panel, brain view: live picture of the selected swimmer's network.
//
//   inputs (left)                 hidden neurons (middle)      motors (right)
//   3-4 "retinas" - one per channel, each a rays_h x rays_v grid of sensors
//   (bottom row looks down, left column looks left) + 5 body senses.
//
// Edges are sparse [source, target, weight] lists from the server. In
// "signal flow" mode an edge's strength is weight x current source activity
// (what is driving the network right now); in "weights" mode it is |weight|.
import { $ } from './api.js';

const cv = $('brainCanvas');
const tip = $('brainTip');
const CH_COLORS = [[91, 209, 139], [245, 158, 63], [154, 167, 255], [224, 93, 93]];
const POS = [245, 158, 63], NEG = [106, 168, 255];

let W = null;          // static world info (sensor layout, motor names)
let sel = null, brain = null, conns = null, uid = null;
let mode = 'flow';
let geo = null;        // node positions from the last draw, for hover

document.querySelectorAll('[data-edge]').forEach(b => b.onclick = () => {
  mode = b.dataset.edge;
  document.querySelectorAll('[data-edge]').forEach(x => x.classList.toggle('on', x === b));
  draw();
});
$('edgeCount').onchange = () => draw();

export const redraw = () => draw();

export function setWorld(w) { W = w; conns = null; uid = null; }

export function update(d) {
  sel = d.sel || null;
  brain = d.brain || null;
  if (!sel) { conns = null; uid = null; }
  else {
    if (sel.uid !== uid) { conns = null; uid = sel.uid; }
    if (brain?.conns) conns = brain.conns;
  }
  draw();
}

const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function layout(w, h) {
  const L = W.senses, K = L.rays_h * L.rays_v, nCh = L.channels.length;
  const cs = Math.max(4, Math.min(16, Math.floor(130 / L.rays_h), Math.floor((h - 120) / nCh / L.rays_v - 18 / L.rays_v)));
  const x0 = 12;
  const grids = [];
  let y = 18;
  for (let c = 0; c < nCh; c++) { grids.push({ x: x0, y, w: L.rays_h * cs, h: L.rays_v * cs }); y += L.rays_v * cs + 20; }
  const propTop = y - 4;
  const inPos = i => {
    if (i < nCh * K) {
      const c = Math.floor(i / K), k = i % K, row = Math.floor(k / L.rays_h), col = k % L.rays_h, g = grids[c];
      return [g.x + col * cs + cs / 2, g.y + (L.rays_v - 1 - row) * cs + cs / 2];
    }
    const p = i - nCh * K;
    return [x0 + 128, propTop + p * 15 + 7];
  };
  const nh = brain.hidden.length;
  const hx = Math.round(w * 0.58), sp = (h - 30) / Math.max(nh, 1);
  const hr = clamp(sp * 0.38, 2.5, 8);
  const hidPos = j => [hx, 15 + sp * (j + 0.5)];
  const ox = w - 92;
  const outPos = j => [ox, h / 2 + (j - (W.motors.length - 1) / 2) * 80];
  return { K, nCh, cs, grids, propTop, inPos, hidPos, outPos, hr, hx, ox };
}

function edgeList(g) {
  const out = [];
  const inp = brain.inputs, hid = brain.hidden;
  const add = (kind, list, srcAct, from, to) => {
    for (const [a, b, wt] of list || []) {
      const s = mode === 'flow' ? wt * (srcAct(a) ?? 0) : wt;
      out.push({ kind, a, b, s, p0: from(a), p1: to(b) });
    }
  };
  add('ih', conns.ih, i => inp[i], g.inPos, g.hidPos);
  add('hh', conns.hh, j => hid[j], g.hidPos, g.hidPos);
  add('ho', conns.ho, j => hid[j], g.hidPos, g.outPos);
  add('io', conns.io, i => inp[i], g.inPos, g.outPos);
  out.sort((x, y) => Math.abs(y.s) - Math.abs(x.s));
  const n = +$('edgeCount').value;
  return out.slice(0, n).filter(e => e.s !== 0);
}

function draw() {
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (!w) return;
  if (cv.width !== w * dpr || cv.height !== h * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  geo = null;
  if (!W || !sel || !brain) {
    ctx.fillStyle = '#8aa0b2'; ctx.font = '13px system-ui';
    ctx.fillText('Click a swimmer in the 3D view to see its brain.', 16, h / 2);
    $('brainSummary').textContent = '';
    return;
  }
  const g = layout(w, h);
  geo = g;
  const L = W.senses;

  // edges (under the nodes)
  if (conns) {
    const edges = edgeList(g);
    const max = Math.abs(edges[0]?.s || 1);
    for (const e of edges) {
      const t = Math.abs(e.s) / max;
      ctx.strokeStyle = rgba(e.s > 0 ? POS : NEG, 0.06 + 0.8 * t);
      ctx.lineWidth = 0.4 + 2.2 * t;
      ctx.beginPath();
      const [x0, y0] = e.p0, [x1, y1] = e.p1;
      ctx.moveTo(x0, y0);
      if (e.kind === 'hh') {
        const bend = 30 + Math.abs(y1 - y0) * 0.25;
        if (e.a === e.b) ctx.arc(x0 + g.hr + 5, y0, 5, Math.PI, Math.PI * 3);
        else ctx.bezierCurveTo(x0 + bend, y0, x1 + bend, y1, x1, y1);
      } else ctx.lineTo(x1, y1);
      ctx.stroke();
    }
  }

  // input retinas
  ctx.font = '11px system-ui';
  L.channels.forEach((name, c) => {
    const gr = g.grids[c];
    ctx.fillStyle = '#8aa0b2';
    ctx.fillText(name, gr.x, gr.y - 4);
    for (let k = 0; k < g.K; k++) {
      const v = brain.inputs[c * g.K + k];
      const [cx, cy] = g.inPos(c * g.K + k);
      ctx.fillStyle = '#0f2231';
      ctx.fillRect(cx - g.cs / 2 + 0.5, cy - g.cs / 2 + 0.5, g.cs - 1, g.cs - 1);
      const signed = name === 'size';         // + heavier (orange), - lighter (blue)
      if (signed ? v !== 0 : v > 0) {
        const col = signed ? (v > 0 ? POS : NEG) : CH_COLORS[c];
        ctx.fillStyle = rgba(col, 0.15 + 0.85 * Math.abs(v));
        ctx.fillRect(cx - g.cs / 2 + 0.5, cy - g.cs / 2 + 0.5, g.cs - 1, g.cs - 1);
      }
    }
  });
  ctx.fillStyle = '#8aa0b2';
  ctx.fillText('body', 12, g.propTop - 4);
  L.proprio.forEach((name, p) => {
    const v = clamp(brain.inputs[g.nCh * g.K + p], -1, 1);
    const y = g.propTop + p * 15;
    ctx.fillStyle = '#8aa0b2'; ctx.fillText(name, 12, y + 10);
    ctx.fillStyle = '#0f2231'; ctx.fillRect(66, y + 2, 58, 10);
    ctx.fillStyle = v >= 0 ? rgba(POS, 0.9) : rgba(NEG, 0.9);
    ctx.fillRect(95, y + 2, v * 29, 10);
  });

  // hidden neurons
  brain.hidden.forEach((a, j) => {
    const [x, y] = g.hidPos(j);
    ctx.beginPath(); ctx.arc(x, y, g.hr, 0, Math.PI * 2);
    ctx.fillStyle = rgba(a >= 0 ? POS : NEG, 0.15 + 0.85 * Math.min(Math.abs(a), 1));
    ctx.fill();
    ctx.strokeStyle = '#3d6079'; ctx.lineWidth = 1; ctx.stroke();
  });
  ctx.fillStyle = '#8aa0b2';
  ctx.fillText(`hidden (${brain.hidden.length})`, g.hx - 26, 11);

  // motors
  W.motors.forEach((name, j) => {
    const v = brain.outputs[j];
    const [x, y] = g.outPos(j);
    ctx.beginPath(); ctx.arc(x, y, 9, 0, Math.PI * 2);
    ctx.fillStyle = rgba(v >= 0 ? POS : NEG, 0.2 + 0.8 * Math.abs(v)); ctx.fill();
    ctx.strokeStyle = '#3d6079'; ctx.stroke();
    ctx.fillStyle = '#d7e3ec'; ctx.font = '12px system-ui';
    ctx.fillText(name, x + 16, y - 6);
    ctx.fillStyle = '#0f2231'; ctx.fillRect(x + 16, y + 1, 64, 8);
    ctx.fillStyle = v >= 0 ? rgba(POS, 0.9) : rgba(NEG, 0.9);
    ctx.fillRect(x + 48, y + 1, v * 32, 8);
    ctx.fillStyle = '#8aa0b2'; ctx.font = '11px system-ui';
    ctx.fillText(describeMotor(name, v), x + 16, y + 22);
  });

  $('brainSummary').innerHTML = (brain.eta ? `Learning rate ${brain.eta}. ` : '')
    + 'Orange = positive, blue = negative. Hover nodes for details.';
}

function describeMotor(name, v) {
  if (name === 'thrust') return `${Math.round((v + 1) * 50)}% power`;
  if (name === 'yaw') return Math.abs(v) < 0.05 ? 'straight' : v > 0 ? 'turning right' : 'turning left';
  if (name === 'pitch') return Math.abs(v) < 0.05 ? 'level' : v > 0 ? 'nosing up' : 'nosing down';
  return v.toFixed(2);
}

cv.addEventListener('mousemove', e => {
  if (!geo || !brain) { tip.style.display = 'none'; return; }
  const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
  const text = hitTest(mx, my);
  if (!text) { tip.style.display = 'none'; return; }
  tip.innerHTML = text;
  tip.style.display = 'block';
  tip.style.left = `${Math.min(e.clientX + 14, innerWidth - 260)}px`;
  tip.style.top = `${e.clientY + 12}px`;
});
cv.addEventListener('mouseleave', () => { tip.style.display = 'none'; });

function degree(kindIn, kindOut, j) {
  if (!conns) return '';
  const inn = kindIn.reduce((n, k) => n + (conns[k] || []).filter(c => c[1] === j).length, 0);
  const out = kindOut.reduce((n, k) => n + (conns[k] || []).filter(c => c[0] === j).length, 0);
  return ` · ${inn} in / ${out} out`;
}

function hitTest(mx, my) {
  const g = geo, L = W.senses;
  for (let c = 0; c < g.nCh; c++) {
    const gr = g.grids[c];
    if (mx >= gr.x && mx < gr.x + gr.w && my >= gr.y && my < gr.y + gr.h) {
      const col = Math.floor((mx - gr.x) / g.cs), rowFromTop = Math.floor((my - gr.y) / g.cs);
      const row = L.rays_v - 1 - rowFromTop, i = c * g.K + row * L.rays_h + col;
      const v = brain.inputs[i];
      const reading = L.channels[c] === 'size'
        ? (v === 0 ? 'no swimmer' : `swimmer ${Math.pow(2, Math.atanh(Math.max(-0.999, Math.min(0.999, v)))).toFixed(2)}× my mass`)
        : `closeness ${v.toFixed(2)}`;
      return `<b>${L.channels[c]}</b> sensor, column ${col + 1}/${L.rays_h}, row ${row + 1}/${L.rays_v} (1 = lowest)<br>${reading}`;
    }
  }
  for (let p = 0; p < L.proprio.length; p++) {
    const y = g.propTop + p * 15;
    if (my >= y && my < y + 15 && mx < 130) return `<b>${L.proprio[p]}</b> ${brain.inputs[g.nCh * g.K + p].toFixed(3)}`;
  }
  for (let j = 0; j < brain.hidden.length; j++) {
    const [x, y] = g.hidPos(j);
    if (Math.hypot(mx - x, my - y) <= Math.max(g.hr, 5) + 2)
      return `<b>hidden neuron ${brain.hidden_ids[j]}</b><br>activation ${brain.hidden[j].toFixed(3)}${degree(['ih', 'hh'], ['hh', 'ho'], j)}`;
  }
  for (let j = 0; j < W.motors.length; j++) {
    const [x, y] = g.outPos(j);
    if (Math.hypot(mx - x, my - y) <= 12) return `<b>${W.motors[j]}</b> ${brain.outputs[j].toFixed(3)}`;
  }
  return null;
}
