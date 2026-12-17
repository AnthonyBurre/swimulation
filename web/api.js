// Talking to the sim server.

export function control(body) {
  return fetch('/control', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
}

export const getJSON = url => fetch(url, { cache: 'no-store' }).then(r => r.json());

export const $ = id => document.getElementById(id);
