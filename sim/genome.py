"""Genotypes: inherited network blueprints, one per slot.

A genome describes a network with up to `max_hidden` hidden neurons:

    ih  input  -> hidden     hh  hidden -> hidden (previous tick, recurrent)
    ho  hidden -> output     io  input  -> output (direct)

Each matrix has a weight array and a boolean mask saying which connections
exist; `neuron` says which hidden neurons exist. Structural mutation flips
masks, so network shape varies across the population while all genomes keep
the same array sizes (and stay vectorizable).

Genomes never change during an agent's life; see brain.py for the running
network, which may.
"""

import colorsys

import numpy as np

from .config import BrainConfig, MutationConfig

MATRICES = ("ih", "hh", "ho", "io")


class GenomeBank:
    def __init__(self, capacity, n_in, n_out, cfg: BrainConfig, seed=0):
        self.cfg = cfg
        self.N, self.n_in, self.n_out = capacity, n_in, n_out
        H = self.H = cfg.max_hidden
        self.shapes = {"ih": (n_in, H), "hh": (H, H), "ho": (H, n_out), "io": (n_in, n_out)}
        self.W = {k: np.zeros((capacity, *s), np.float32) for k, s in self.shapes.items()}
        self.M = {k: np.zeros((capacity, *s), bool) for k, s in self.shapes.items()}
        self.b_h = np.zeros((capacity, H), np.float32)
        self.b_o = np.zeros((capacity, n_out), np.float32)
        self.neuron = np.zeros((capacity, H), bool)
        self.eta = np.zeros(capacity, np.float32)   # learning-rate gene (used if plasticity is on)
        self.cap = np.zeros(capacity, np.float32)   # energy-capacity gene (fat storage -> body size)
        self.eye = np.ones(capacity, np.float32)    # eye gene: field of view and cone width (focal length)
        self.think = np.ones(capacity, np.float32)  # thinking-rate gene: ticks per thought, rounded when used
        size = sum(int(np.prod(s)) for s in self.shapes.values())
        self._proj = np.random.default_rng(seed + 12345).normal(size=(size, 2)).astype(np.float32)

    # ---------------------------------------------------------------- helpers
    def allowed(self, k):
        return k != "io" or self.cfg.direct_io

    def _valid(self, k, i):
        """Where connections may exist in slot i, given which neurons exist."""
        n = self.neuron[i]
        s = self.shapes[k]
        if k == "ih":
            return np.broadcast_to(n[None, :], s)
        if k == "hh":
            return n[:, None] & n[None, :]
        if k == "ho":
            return np.broadcast_to(n[:, None], s)
        return np.ones(s, bool)

    def _scale(self, k):
        c = self.cfg
        rows = {"ih": self.n_in, "hh": max(c.init_hidden, 1), "ho": max(c.init_hidden, 1), "io": self.n_in}[k]
        return c.weight_scale / np.sqrt(max(rows * c.init_density, 1.0))

    # ---------------------------------------------------------------- creation
    def randomize(self, idx, rng, cap=400.0):
        """Fresh random genomes (for newcomers), with energy capacity `cap`."""
        idx = np.asarray(idx, np.int64)
        n, c, H = idx.size, self.cfg, self.H
        if n == 0:
            return
        most = min(c.init_hidden, H)
        fewest = min(c.init_hidden_min, most)
        k_on = rng.integers(fewest, most + 1, n) if fewest < most else np.full(n, most)
        order = rng.random((n, H)).argsort(axis=1)
        neuron = np.zeros((n, H), bool)
        np.put_along_axis(neuron, order, np.arange(H) < k_on[:, None], axis=1)
        self.neuron[idx] = neuron
        for k, s in self.shapes.items():
            M = (rng.random((n, *s)) < c.init_density) & self.allowed(k)
            if k == "ih":
                M &= neuron[:, None, :]
            elif k == "hh":
                M &= neuron[:, :, None] & neuron[:, None, :]
            elif k == "ho":
                M &= neuron[:, :, None]
            self.M[k][idx] = M
            self.W[k][idx] = rng.normal(0, self._scale(k), (n, *s)) * M
        self.b_h[idx] = 0
        self.b_o[idx] = 0
        self.b_o[idx, 0] = c.swim_urge          # motor 0 is thrust
        self.eta[idx] = rng.normal(0, 1, n) if c.plasticity != "none" else 0
        self.cap[idx] = cap
        self.eye[idx] = 1.0
        # evenly spread on a log scale: 1 to 2 ticks is as big a step as 8 to 16
        self.think[idx] = c.think_max ** rng.random(n) if c.think_max > 1 else 1.0

    def inherit(self, children, parents, m: MutationConfig, rng, cap_range=(50.0, 1500.0), eye_range=(0.25, 2.5)):
        """Copy parents' genomes into child slots, then mutate them."""
        for k in MATRICES:
            self.W[k][children] = self.W[k][parents]
            self.M[k][children] = self.M[k][parents]
        for arr in (self.b_h, self.b_o, self.neuron, self.eta, self.cap, self.eye, self.think):
            arr[children] = arr[parents]
        self.mutate(np.asarray(children, np.int64), m, rng, cap_range, eye_range)

    # ---------------------------------------------------------------- mutation
    def mutate(self, idx, m: MutationConfig, rng, cap_range=(50.0, 1500.0), eye_range=(0.25, 2.5)):
        if idx.size == 0:
            return
        for k in MATRICES:
            W, M = self.W[k][idx], self.M[k][idx]
            hit = (rng.random(W.shape) < m.weight_rate) & M
            self.W[k][idx] = W + hit * rng.normal(0, m.weight_sigma, W.shape).astype(np.float32)
        hb = (rng.random((idx.size, self.H)) < m.weight_rate) & self.neuron[idx]
        self.b_h[idx] += hb * rng.normal(0, m.weight_sigma, hb.shape).astype(np.float32)
        ob = rng.random((idx.size, self.n_out)) < m.weight_rate
        self.b_o[idx] += ob * rng.normal(0, m.weight_sigma, ob.shape).astype(np.float32)
        if self.cfg.plasticity != "none":
            self.eta[idx] += rng.normal(0, m.eta_sigma, idx.size).astype(np.float32)
        if m.cap_sigma > 0:   # multiplicative, so big and small bodies change by similar fractions
            self.cap[idx] *= np.exp(rng.normal(0, m.cap_sigma, idx.size)).astype(np.float32)
        lo, hi = cap_range
        self.cap[idx] = np.clip(self.cap[idx], lo, max(lo, hi))
        if m.eye_sigma > 0:   # multiplicative too: halving and doubling the view are equally likely
            self.eye[idx] *= np.exp(rng.normal(0, m.eye_sigma, idx.size)).astype(np.float32)
        self.eye[idx] = np.clip(self.eye[idx], *eye_range)
        if self.cfg.think_max > 1:
            self.think[idx] *= np.exp(rng.normal(0, m.think_sigma, idx.size)).astype(np.float32)
            self.think[idx] = np.clip(self.think[idx], 1, self.cfg.think_max)
        for i in idx:
            if rng.random() < m.add_neuron:
                self._add_neuron(i, rng)
            if rng.random() < m.remove_neuron:
                self._remove_neuron(i, rng)
            if rng.random() < m.add_connection:
                self._toggle_connection(i, rng, add=True)
            if rng.random() < m.remove_connection:
                self._toggle_connection(i, rng, add=False)

    def _toggle_connection(self, i, rng, add):
        options = []
        for k in MATRICES:
            if not self.allowed(k):
                continue
            cand = self._valid(k, i) & ~self.M[k][i] if add else self.M[k][i]
            flat = np.flatnonzero(cand)
            if flat.size:
                options.append((k, flat))
        if not options:
            return
        sizes = np.array([f.size for _, f in options], float)
        k, flat = options[rng.choice(len(options), p=sizes / sizes.sum())]
        j = np.unravel_index(rng.choice(flat), self.shapes[k])
        self.M[k][i][j] = add
        self.W[k][i][j] = rng.normal(0, self._scale(k)) if add else 0.0

    def _clear_neuron(self, i, j):
        self.M["ih"][i][:, j] = False
        self.M["hh"][i][j, :] = False
        self.M["hh"][i][:, j] = False
        self.M["ho"][i][j, :] = False
        self.W["ih"][i][:, j] = 0
        self.W["hh"][i][j, :] = 0
        self.W["hh"][i][:, j] = 0
        self.W["ho"][i][j, :] = 0
        self.b_h[i, j] = 0

    def _add_neuron(self, i, rng):
        off = np.flatnonzero(~self.neuron[i])
        if off.size == 0:
            return
        j = rng.choice(off)
        self._clear_neuron(i, j)
        self.neuron[i, j] = True
        ins = rng.random(self.n_in) < self.cfg.init_density
        self.M["ih"][i][:, j] = ins
        self.W["ih"][i][:, j] = rng.normal(0, self._scale("ih"), self.n_in) * ins
        outs = rng.random(self.n_out) < 0.5
        outs[rng.integers(self.n_out)] = True            # always drive at least one motor
        self.M["ho"][i][j, :] = outs
        self.W["ho"][i][j, :] = rng.normal(0, self._scale("ho"), self.n_out) * outs

    def _remove_neuron(self, i, rng):
        on = np.flatnonzero(self.neuron[i])
        if on.size == 0:
            return
        j = rng.choice(on)
        self._clear_neuron(i, j)
        self.neuron[i, j] = False

    # ---------------------------------------------------------------- reporting
    def counts(self, idx):
        """(hidden neurons, connections) per slot."""
        neurons = self.neuron[idx].sum(axis=1)
        conns = sum(self.M[k][idx].reshape(len(np.atleast_1d(idx)), -1).sum(axis=1) for k in MATRICES)
        return neurons, conns

    def colors(self, idx):
        """Similar genomes -> similar colours, so lineages are visible."""
        idx = np.atleast_1d(idx)
        flat = np.concatenate([(self.W[k][idx] * self.M[k][idx]).reshape(idx.size, -1) for k in MATRICES], axis=1)
        z = flat @ self._proj / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-6)
        hue = (np.arctan2(z[:, 1], z[:, 0]) / (2 * np.pi)) % 1.0
        sat = 0.45 + 0.5 * np.tanh(np.linalg.norm(z, axis=1))
        return np.array([colorsys.hsv_to_rgb(h, s, 0.95) for h, s in zip(hue, sat)])

    def export(self, idx):
        d = {f"W_{k}": self.W[k][idx] for k in MATRICES}
        d.update({f"M_{k}": self.M[k][idx] for k in MATRICES})
        d.update(b_h=self.b_h[idx], b_o=self.b_o[idx], neuron=self.neuron[idx], eta=self.eta[idx],
                 cap=self.cap[idx], eye=self.eye[idx], think=self.think[idx])
        return d

    def load(self, idx, d, default_cap=400.0):
        for k in MATRICES:
            self.W[k][idx] = d[f"W_{k}"]
            self.M[k][idx] = d[f"M_{k}"]
        self.b_h[idx], self.b_o[idx] = d["b_h"], d["b_o"]
        self.neuron[idx], self.eta[idx] = d["neuron"], d["eta"]
        self.cap[idx] = d["cap"] if "cap" in d else default_cap   # saves from before the capacity gene
        self.eye[idx] = d["eye"] if "eye" in d else 1.0
        self.think[idx] = d["think"] if "think" in d else 1.0
