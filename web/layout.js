// Panel layout: Ecosystem, Swimmer and Settings are independent windows that
// can each be opened or closed at any time and docked on either side. Open
// panels in the same dock stack and share its height. The arrangement is
// remembered in this browser.
import { $ } from './api.js';

const PANELS = ['eco', 'swimmer', 'settings'];
const KEYS = { e: 'eco', w: 'swimmer', s: 'settings' };
const DEFAULTS = {
  eco: { open: true, dock: 'left' },
  swimmer: { open: true, dock: 'right' },
  settings: { open: false, dock: 'left' },
};
const STORE = 'sim.layout.v1';

let state = structuredClone(DEFAULTS);
try {
  const saved = JSON.parse(localStorage.getItem(STORE) || 'null');
  for (const id of PANELS) if (saved?.[id]) state[id] = { ...state[id], ...saved[id] };
} catch { /* storage unavailable: use defaults */ }

const listeners = [];
export const onOpen = fn => listeners.push(fn);

function save() {
  try { localStorage.setItem(STORE, JSON.stringify(state)); } catch { /* ignore */ }
}

function apply(id) {
  const win = $(`win-${id}`), s = state[id];
  const dock = $(s.dock === 'right' ? 'dockR' : 'dockL');
  if (win.parentElement !== dock) dock.appendChild(win);
  win.hidden = !s.open;
  win.querySelector('.win-move').textContent = s.dock === 'right' ? '⇤' : '⇥';
  win.querySelector('.win-move').title = `Move to the ${s.dock === 'right' ? 'left' : 'right'} side`;
  const btn = document.querySelector(`[data-win="${id}"]`);
  btn.classList.toggle('on', s.open);
  btn.setAttribute('aria-pressed', s.open);
}

export function setOpen(id, open) {
  const was = state[id].open;
  state[id].open = open;
  apply(id);
  save();
  if (open && !was) requestAnimationFrame(() => listeners.forEach(fn => fn(id)));
}
export const open = id => setOpen(id, true);
export const toggle = id => setOpen(id, !state[id].open);

function move(id) {
  state[id].dock = state[id].dock === 'right' ? 'left' : 'right';
  apply(id);
  save();
  requestAnimationFrame(() => listeners.forEach(fn => fn(id)));
}

for (const id of PANELS) {
  const win = $(`win-${id}`);
  win.querySelector('.win-close').onclick = () => setOpen(id, false);
  win.querySelector('.win-move').onclick = () => move(id);
  document.querySelector(`[data-win="${id}"]`).onclick = () => toggle(id);
  apply(id);
}

$('resetLayout').onclick = () => {
  state = structuredClone(DEFAULTS);
  PANELS.forEach(apply);
  save();
  requestAnimationFrame(() => PANELS.forEach(id => listeners.forEach(fn => fn(id))));
};

addEventListener('keydown', e => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.('input, select, textarea')) return;
  const id = KEYS[e.key.toLowerCase()];
  if (id) { toggle(id); e.preventDefault(); }
});
