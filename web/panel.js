// Toolbar run controls, the Ecosystem panel (status, trend chart) and the
// selected swimmer's details at the top of the Swimmer panel.
import { $, control } from './api.js';

const SERIES_COLORS = ['#f59e3f', '#5bd18b', '#6aa8ff', '#e05d5d', '#c792ea', '#e6d36a', '#7fd6d0'];
let state = null;
let chartData = {};

$('pause').onclick = () => control({ cmd: 'pause', value: !state?.paused });
document.querySelectorAll('[data-speed]').forEach(b => b.onclick = () => control({ cmd: 'speed', value: +b.dataset.speed }));
$('turbo').onclick = () => control({ cmd: 'turbo', value: !state?.turbo });
$('save').onclick = () => control({ cmd: 'save' });

export const following = () => $('follow').checked;

export function update(d) {
  state = d;
  if (d.chart) chartData = d.chart;
  document.querySelectorAll('[data-speed]').forEach(b => b.classList.toggle('on', !d.turbo && +b.dataset.speed === d.speed));
  $('turbo').classList.toggle('on', d.turbo);
  $('pause').classList.toggle('on', d.paused);
  $('pause').textContent = d.paused ? 'Resume' : 'Pause';
  $('msg').textContent = d.msg || '';
  $('status').innerHTML = Object.entries(d.status).map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('');
  const s = d.sel;
  $('selTag').textContent = s ? `#${s.uid} · gen ${s.generation}` : 'none selected';
  const cell = (k, v) => `<span class="k">${k}</span><span class="v">${v}</span>`;
  $('selected').className = s ? 'grid2' : 'hint';
  $('selected').innerHTML = s
    ? cell('energy', `${s.energy} / ${s.capacity}`) + cell('age', s.age)
      + cell('mass', s.mass) + cell('kills', s.kills)
      + cell('plankton', s.food) + cell('depth', s.depth)
      + cell('speed', s.speed) + cell('offspring', s.offspring)
      + cell('brain', `${s.neurons}n / ${s.connections}c`) + (s.interval > 1 ? cell('thinks every', `${s.interval} ticks`) : '')
      + cell('eye', `${s.eye_deg[0]}°×${s.eye_deg[1]}°`) + cell('sight', s.sight)
      + `<span class="k" style="grid-column:1/-1">${s.parent >= 0 ? `child of #${s.parent}` : 'random newcomer'}</span>`
    : 'Click a swimmer in the 3D view to inspect it.';
}

function drawChart() {
  const cv = $('chart'), ctx = cv.getContext('2d');
  const dpr = devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (!w) return;
  if (cv.width !== w * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const entries = Object.entries(chartData);
  const legend = [];
  entries.forEach(([name, vals], i) => {
    const color = SERIES_COLORS[i % SERIES_COLORS.length];
    const last = vals.length ? +(+vals[vals.length - 1]).toFixed(2) : '-';
    legend.push(`<div><span class="sw" style="background:${color}"></span>${name}: <b>${last}</b></div>`);
    if (vals.length < 2) return;
    const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
    ctx.strokeStyle = color; ctx.lineWidth = 1.5; ctx.beginPath();
    vals.forEach((v, k) => {
      const x = 6 + (k / (vals.length - 1)) * (w - 12), y = h - 8 - ((v - lo) / span) * (h - 16);
      k ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
  });
  if (!entries.some(([, v]) => v.length > 1)) {
    ctx.fillStyle = '#8aa0b2'; ctx.font = '12px system-ui';
    ctx.fillText('Waiting for data…', 10, h / 2);
  }
  $('legend').innerHTML = legend.join('') + '<div class="hint">each line scaled to its own range</div>';
}
setInterval(drawChart, 500);
