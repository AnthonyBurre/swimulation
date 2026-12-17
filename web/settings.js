// Settings tab: a form generated from the server's /schema.
// Live settings are sent as soon as they change; the rest are held as
// "pending" and sent along with a restart.
import { $, control, getJSON } from './api.js';

let schema = [];
const pending = {};          // key -> value, restart-only changes not yet applied
let liveTimer = null;
const liveQueue = {};

export async function load() {
  schema = await getJSON('/schema');
  for (const k of Object.keys(pending)) delete pending[k];
  render();
}

function render() {
  const form = $('settingsForm');
  const open = new Set([...form.querySelectorAll('details[open]')].map(d => d.dataset.group));
  if (!form.childElementCount) ['brain', 'mutation'].forEach(g => open.add(g));
  form.innerHTML = '';
  hideTip();
  for (const group of schema) {
    const det = document.createElement('details');
    det.dataset.group = group.key;
    det.open = open.has(group.key);
    det.innerHTML = `<summary>${group.title}</summary><div class="doc">${group.doc}</div>`;
    for (const item of group.items) det.appendChild(knobRow(item));
    form.appendChild(det);
  }
  updatePending();
}

function knobRow(item) {
  const row = document.createElement('div');
  row.className = 'knob';
  row.dataset.key = item.key;
  const value = item.key in pending ? pending[item.key] : item.value;
  row.innerHTML = `<div class="name">${item.label}
      <span class="tag ${item.live ? 'live' : ''}">${item.live ? 'live' : 'restart'}</span></div>
    <div class="ctl"></div>`;
  const ctl = row.querySelector('.ctl');
  const name = row.querySelector('.name');
  name.onmouseenter = e => showTip(item, e);
  name.onmousemove = e => placeTip(e);
  name.onmouseleave = hideTip;
  const onChange = v => change(item, v, row);

  if (item.type === 'bool') {
    const cb = Object.assign(document.createElement('input'), { type: 'checkbox', checked: !!value });
    cb.onchange = () => onChange(cb.checked);
    ctl.appendChild(cb);
  } else if (item.choices) {
    const sel = document.createElement('select');
    sel.innerHTML = item.choices.map(c => `<option ${c === value ? 'selected' : ''}>${c}</option>`).join('');
    sel.onchange = () => onChange(sel.value);
    ctl.appendChild(sel);
  } else {
    const attrs = { min: item.lo ?? '', max: item.hi ?? '', step: item.step ?? 'any', value };
    const range = Object.assign(document.createElement('input'), { type: 'range', ...attrs });
    const num = Object.assign(document.createElement('input'), { type: 'number', ...attrs });
    range.oninput = () => { num.value = range.value; onChange(+range.value); };
    num.onchange = () => { range.value = num.value; onChange(+num.value); };
    ctl.append(range, num);
  }
  if (item.key in pending) row.classList.add('pending');
  return row;
}

// Hover tooltip: what the setting does, its range and default, and when it applies.
const tip = $('knobTip');
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

function showTip(item, e) {
  const meta = [];
  if (item.choices) meta.push(`options: ${item.choices.join(', ')}`);
  else if (item.lo != null && item.hi != null) meta.push(`range ${item.lo} – ${item.hi}`);
  if (item.default !== undefined) meta.push(`default ${item.type === 'bool' ? (item.default ? 'on' : 'off') : item.default}`);
  meta.push(item.live ? 'applies immediately' : 'applies on restart');
  tip.innerHTML = `<b>${esc(item.label)}</b>${esc(item.help || '')}
    <div class="meta">${meta.map(esc).join(' · ')}<br><code>${esc(item.key)}</code></div>`;
  tip.style.display = 'block';
  placeTip(e);
}

function placeTip(e) {
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 10;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}

function hideTip() { tip.style.display = 'none'; }

function change(item, v, row) {
  if (item.live) {
    item.value = v;
    liveQueue[item.key] = v;
    clearTimeout(liveTimer);
    liveTimer = setTimeout(() => {
      control({ cmd: 'settings', values: { ...liveQueue } });
      for (const k of Object.keys(liveQueue)) delete liveQueue[k];
    }, 250);
    return;
  }
  if (v === item.value) delete pending[item.key]; else pending[item.key] = v;
  row.classList.toggle('pending', item.key in pending);
  updatePending();
}

function updatePending() {
  const n = Object.keys(pending).length;
  $('discard').disabled = n === 0;
  $('restart').textContent = n ? `Restart with ${n} change${n > 1 ? 's' : ''}` : 'Restart run';
  $('pendingNote').textContent = n ? '' : 'Starts a fresh population';
}

$('restart').onclick = () => control({ cmd: 'reset', values: { ...pending } });
$('discard').onclick = () => { for (const k of Object.keys(pending)) delete pending[k]; render(); };
