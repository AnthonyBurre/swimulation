"""Phenotypes: the running networks, built from genomes at birth.

Each time a swimmer thinks:

    hidden = tanh( inputs · W_ih + prev_hidden · W_hh + b_h )   (only existing neurons)
    motors = tanh( hidden · W_ho + inputs · W_io + b_o )        -> thrust, yaw, pitch

With plasticity "oja", the input->hidden weights (and optionally the recurrent
ones) change every tick by Oja's rule, an unsupervised Hebbian update:

    dW = eta * (pre ⊗ post - post² · W)       applied only to existing connections

A swimmer thinks every `interval` ticks, from its thinking-rate gene. In between, its motors
hold their last output, and its memory and learning stand still. `fired` counts the neurons that
fired this tick, for the energy bill: any sensory, hidden or motor neuron whose signal isn't 0,
except sensory neurons connected to nothing.

eta comes from the genome's learning-rate gene. What is learned dies with the
agent: children start again from the genome.
"""

import numpy as np

from .config import BrainConfig
from .genome import MATRICES, GenomeBank


class Brains:
    def __init__(self, bank: GenomeBank, cfg: BrainConfig):
        self.bank, self.cfg = bank, cfg
        N, H = bank.N, bank.H
        self.W = {k: np.zeros_like(bank.W[k]) for k in MATRICES}
        self.M = {k: np.zeros_like(bank.M[k]) for k in MATRICES}
        self.b_h = np.zeros_like(bank.b_h)
        self.b_o = np.zeros_like(bank.b_o)
        self.neuron = np.zeros_like(bank.neuron)
        self.eta = np.zeros(N, np.float32)
        self.h = np.zeros((N, H), np.float32)
        self.x = np.zeros((N, bank.n_in), np.float32)
        self.out = np.zeros((N, bank.n_out), np.float32)
        self.interval = np.ones(N, np.int64)            # ticks per thought
        self.wait = np.zeros(N, np.int64)               # ticks until the next one
        self.wired = np.zeros((N, bank.n_in), bool)     # sensory neurons connected to anything
        self.fired = np.zeros(N, np.int64)

    def install(self, idx):
        """Build fresh networks from the genomes in these slots (at birth)."""
        b = self.bank
        for k in MATRICES:
            self.M[k][idx] = b.M[k][idx]
            self.W[k][idx] = b.W[k][idx] * b.M[k][idx]
        self.neuron[idx] = b.neuron[idx]
        self.b_h[idx] = b.b_h[idx] * b.neuron[idx]
        self.b_o[idx] = b.b_o[idx]
        self.eta[idx] = self.cfg.eta_max * np.tanh(b.eta[idx]) if self.cfg.plasticity == "oja" else 0
        self.h[idx] = 0
        self.x[idx] = 0
        self.out[idx] = 0
        self.interval[idx] = np.clip(np.rint(b.think[idx]), 1, self.cfg.think_max)
        self.wait[idx] = 0
        self.wired[idx] = self.M["ih"][idx].any(axis=2) | self.M["io"][idx].any(axis=2)
        self.fired[idx] = 0

    def due(self, alive):
        """Who thinks this tick."""
        return alive & (self.wait <= 0)

    def think(self, obs, alive):
        motors = np.zeros((len(obs), self.bank.n_out), np.float32)
        idx = np.flatnonzero(self.due(alive))
        self.fired[:] = 0
        self.wait[idx] = self.interval[idx]
        self.wait -= alive
        if idx.size == 0:
            motors[alive] = self.out[alive]
            return motors
        c = self.cfg
        x, hp = obs[idx], self.h[idx]
        pre = (np.einsum("ni,nih->nh", x, self.W["ih"][idx]) + self.b_h[idx]
               + np.einsum("nj,njh->nh", hp, self.W["hh"][idx]))
        hid = (np.tanh(pre) * self.neuron[idx]).astype(np.float32)
        o = np.einsum("nh,nho->no", hid, self.W["ho"][idx]) + self.b_o[idx]
        if c.direct_io:
            o += np.einsum("ni,nio->no", x, self.W["io"][idx])
        o = np.nan_to_num(np.tanh(o))
        if c.plasticity == "oja":
            self._oja(idx, "ih", x, hid)
            if c.plastic_recurrent:
                self._oja(idx, "hh", hp, hid)
        self.h[idx], self.x[idx], self.out[idx] = hid, x, o
        self.fired[idx] = ((x != 0) & self.wired[idx]).sum(1) + (hid != 0).sum(1) + (o != 0).sum(1)
        motors[alive] = self.out[alive]
        return motors

    def _oja(self, idx, k, pre, post):
        # Oja's rule assumes bounded activity. Hidden neurons already are; the senses can pass 1
        pre = np.clip(pre, -1, 1)
        W = self.W[k][idx]
        dW = pre[:, :, None] * post[:, None, :] - (post ** 2)[:, None, :] * W
        W = W + self.eta[idx][:, None, None] * dW * self.M[k][idx]
        self.W[k][idx] = np.clip(W, -5, 5)

    def inspect(self, i, weights=True):
        """Live state of one network for the viewer. Hidden neurons are listed by
        position in `hidden_ids`; connections are sparse [source, target, weight]."""
        on = np.flatnonzero(self.neuron[i])
        pos = {int(j): p for p, j in enumerate(on)}
        d = {"inputs": np.round(self.x[i], 3).tolist(),
             "hidden_ids": on.tolist(),
             "hidden": np.round(self.h[i, on], 3).tolist(),
             "outputs": np.round(self.out[i], 3).tolist(),
             "eta": round(float(self.eta[i]), 4)}
        if weights:
            conns = {}
            for k in MATRICES:
                r, c = np.nonzero(self.M[k][i])
                w = self.W[k][i][r, c]
                if k in ("hh", "ho"):
                    r = [pos[int(j)] for j in r]
                if k in ("ih", "hh"):
                    c = [pos[int(j)] for j in c]
                conns[k] = [[int(a), int(b), round(float(v), 3)] for a, b, v in zip(r, c, w)]
            d["conns"] = conns
        return d
