"""The open-ended ecosystem: the life cycle that ties everything together.

Each tick:
    senses  -> inputs for every living swimmer        (senses.py)
    brains  -> motor commands                         (brain.py)
    world   -> movement, eating, energy, starvation   (world.py)
    ecology -> old age, births, random newcomers      (this file)

There is no fitness function and there are no generations. A swimmer with
enough energy (and old enough) gives part of it to a child whose genome is a
mutated copy of its own (genome.py). Thinking costs energy per neuron
that fires (ecology.fire_cost), and hidden neurons add mass, so network size and
thinking rate are under selection too.

Body mass = lean body + fat storage (the energy-capacity gene) + brain (hidden
neurons), relative to a standard newcomer. Mass sets size, metabolism, speed,
and with open feeding, who can eat whom. The eye gene sets each swimmer's
field of view, cone width and sight range (senses.py).
"""

import json
import secrets

import numpy as np

# one record per individual ever born: died is the tick it died, -1 while alive
LINEAGE = ("uid", "parent", "tick", "neurons", "cap", "eye", "died")
NAME_CHARS = "abcdefghjkmnpqrstuvwxyz23456789"     # no 0/o, 1/l/i


def new_name():
    """A short random run name, e.g. 'k7q2mz'. Not from the run's seed, so it never shifts the sim."""
    return "".join(secrets.choice(NAME_CHARS) for _ in range(6))

from .brain import Brains
from .config import SimConfig, from_dict, to_dict
from .genome import GenomeBank
from .senses import Senses, eye_limits
from .world import MOTORS, World

SAMPLE_EVERY = 50
EXTRA = ("config", "generation", "tick", "uid", "next_uid", "lineage", "name", "gained")   # saved arrays that aren't genome


class Ecosystem:
    def __init__(self, cfg: SimConfig, name=None):
        self.cfg = cfg
        self.name = name or new_name()
        N = cfg.ecology.capacity
        self.rng = np.random.default_rng(cfg.seed)
        self.world = World(cfg.world, N, self.rng, cfg.body, cfg.predation)
        self.senses = Senses(cfg.senses, N)
        self.genomes = GenomeBank(N, self.senses.dim, len(MOTORS), cfg.brain, cfg.seed)
        self.brains = Brains(self.genomes, cfg.brain)

        self.uid = np.full(N, -1, np.int64)          # unique id per individual (slots get reused)
        self.parent_uid = np.full(N, -1, np.int64)
        self.generation = np.zeros(N, np.int64)      # births since a random ancestor
        self.offspring = np.zeros(N, np.int64)       # children born to this individual so far
        self.n_neurons = np.zeros(N, np.int64)
        self.n_conns = np.zeros(N, np.int64)
        self.next_uid = 0
        self._lineage = []                           # chunks of birth records, see LINEAGE
        self._deaths = []                            # chunks of (uid, tick), folded into the records
        self.births = self.starved = self.died_old = self.newcomers = self.eaten = 0
        self.history = {k: [] for k in ("population", "mean generation", "food/agent/1k",
                                        "mean neurons", "mean connections", "mean mass", "mean eye")}
        self._food = self._agent_ticks = 0
        self._spawn_newcomers(min(cfg.ecology.initial, N))

    # ---------------------------------------------------------------- life cycle
    def _register(self, idx, parents=None, record=True):
        """Bookkeeping for new individuals, then build their brains."""
        n = idx.size
        self.uid[idx] = np.arange(self.next_uid, self.next_uid + n)
        self.next_uid += n
        self.parent_uid[idx] = -1 if parents is None else self.uid[parents]
        self.generation[idx] = 0 if parents is None else self.generation[parents] + 1
        self.offspring[idx] = 0
        self.n_neurons[idx], self.n_conns[idx] = self.genomes.counts(idx)
        if record:
            self._lineage.append(np.stack([self.uid[idx], self.parent_uid[idx], np.full(n, self.world.tick),
                                           self.n_neurons[idx], np.round(self.genomes.cap[idx]),
                                           np.round(self.genomes.eye[idx] * 1000), np.full(n, -1)]).T.astype(np.int64))
            if len(self._lineage) >= 1000 or len(self._deaths) >= 1000:
                self.lineage()                       # fold the small chunks into one
        self.world.cap[idx] = self.genomes.cap[idx]
        self.senses.eye[idx] = self.genomes.eye[idx]
        self.brains.install(idx)
        self.world.color[idx] = self.genomes.colors(idx)

    def _spawn_newcomers(self, n):
        free = np.flatnonzero(~self.world.alive)[:n]
        if free.size == 0:
            return
        self.genomes.randomize(free, self.rng, self.cfg.world.max_energy)
        self.world.spawn(free)
        self._register(free)
        self.newcomers += free.size

    def _reproduce(self):
        w, e, rng = self.world, self.cfg.ecology, self.rng
        ready = np.flatnonzero(w.alive & (w.energy >= e.repro_energy) & (w.age >= e.min_age))
        free = np.flatnonzero(~w.alive)
        k = min(ready.size, free.size)
        if k == 0:
            return
        parents = rng.permutation(ready)[:k]
        kids = free[:k]
        w.energy[parents] -= e.child_energy
        b = self.cfg.body
        self.genomes.inherit(kids, parents, self.cfg.mutation, rng, (b.cap_min, b.cap_max),
                             eye_limits(self.cfg.senses))
        w.spawn(kids, pos=w.pos[parents] + rng.normal(0, 1.5, (k, 3)), energy=e.child_energy)
        self._register(kids, parents)
        self.offspring[parents] += 1                 # parents are distinct, so no double counting
        self.births += k

    def _update_mass(self):
        b, w = self.cfg.body, self.world
        standard = b.lean_mass + b.fat_mass * self.cfg.world.max_energy + b.neuron_mass * self.cfg.brain.init_hidden
        mass = b.lean_mass + b.fat_mass * w.cap + b.neuron_mass * self.n_neurons
        w.mass = np.maximum(mass / max(standard, 1e-9), 1e-3)

    def step(self):
        w, e = self.world, self.cfg.ecology
        self._update_mass()
        obs = self.senses.observe(w, self.brains.due(w.alive))
        motors = self.brains.think(obs, w.alive)
        was = w.alive.copy()
        ate, starved = w.step(motors, e.fire_cost * self.brains.fired)
        old = w.alive & (w.age > e.max_age)
        w.kill(old)
        gone = np.flatnonzero(was & ~w.alive)             # before births reuse the slots
        if gone.size:
            self._deaths.append(np.stack([self.uid[gone], np.full(gone.size, w.tick)]).T)
        self.starved += int(starved.sum())
        self.eaten += int(w.eaten.sum())
        self.died_old += int(old.sum())
        self._food += int(ate.sum())
        self._agent_ticks += int(w.alive.sum())

        self._reproduce()
        pop = int(w.alive.sum())
        if pop < e.min_population:
            self._spawn_newcomers(e.min_population - pop)
        if w.tick % SAMPLE_EVERY == 0:
            self._sample()

    def _sample(self):
        al = self.world.alive
        any_ = al.any()
        h = self.history
        h["population"].append(int(al.sum()))
        h["mean generation"].append(round(float(self.generation[al].mean()), 2) if any_ else 0)
        h["food/agent/1k"].append(round(1000 * self._food / max(self._agent_ticks, 1), 2))
        h["mean neurons"].append(round(float(self.n_neurons[al].mean()), 2) if any_ else 0)
        h["mean connections"].append(round(float(self.n_conns[al].mean()), 1) if any_ else 0)
        h["mean mass"].append(round(float(self.world.mass[al].mean()), 3) if any_ else 0)
        h["mean eye"].append(round(float(self.senses.eye[al].mean()), 3) if any_ else 0)
        self._food = self._agent_ticks = 0
        for v in h.values():
            del v[:-600]

    # ---------------------------------------------------------------- reporting
    def status(self):
        w = self.world
        al = w.alive
        s = {"run": self.name, "tick": w.tick, "population": int(al.sum()), "births": self.births,
             "starved": self.starved, "eaten": self.eaten, "died of age": self.died_old,
             "random newcomers": self.newcomers}
        if al.any():
            s.update({"max generation": int(self.generation[al].max()),
                      "oldest": int(w.age[al].max()),
                      "neurons (mean / max)": f"{self.n_neurons[al].mean():.1f} / {self.n_neurons[al].max()}",
                      "connections (mean)": round(float(self.n_conns[al].mean()), 1),
                      "mass (mean / max)": f"{w.mass[al].mean():.2f} / {w.mass[al].max():.2f}",
                      "energy capacity (mean)": round(float(w.cap[al].mean())),
                      "eye gene (mean / range)": f"{self.senses.eye[al].mean():.2f} / "
                                                 f"{self.senses.eye[al].min():.2f}–{self.senses.eye[al].max():.2f}"})
            if self.cfg.brain.think_max > 1:
                iv = self.brains.interval[al]
                s["ticks per thought (mean / range)"] = f"{iv.mean():.1f} / {iv.min()}–{iv.max()}"
            if self.cfg.brain.plasticity != "none":
                s["learning rate (mean)"] = round(float(self.brains.eta[al].mean()), 4)
        s["plankton available"] = int(w.food_active.sum())
        s["time of day"] = f"{(w.tick / w.cfg.day_length) % 1:.0%} past dawn, light {w.light():.2f}"
        s["algae / animals"] = f"{int((w.food_active & ~w.animal).sum())} / {int((w.food_active & w.animal).sum())}"
        if w.cfg.day_rise:
            s["energy now (algae / animals)"] = f"{w.day_worth(False):.2f}× / {w.day_worth(True):.2f}×"
        return s

    def chart(self):
        return {k: v[-300:] for k, v in self.history.items()}

    def static_info(self):
        info = self.world.static_info()
        info.update(senses=self.senses.layout(), motors=list(MOTORS), max_hidden=self.genomes.H)
        return info

    def agent_info(self, i):
        w = self.world
        if i is None or not (0 <= i < w.N) or not w.alive[i]:
            return None
        return {"slot": int(i), "uid": int(self.uid[i]), "parent": int(self.parent_uid[i]),
                "generation": int(self.generation[i]), "energy": round(float(w.energy[i]), 1),
                "capacity": round(float(w.cap[i])), "mass": round(float(w.mass[i]), 2),
                "kills": int(w.kills[i]),
                "age": int(w.age[i]), "food": int(w.food_eaten[i]), "offspring": int(self.offspring[i]),
                "depth": round(float(w.surface - w.pos[i, 1]), 1),
                "speed": round(float(np.linalg.norm(w.vel[i])), 2),
                "interval": int(self.brains.interval[i]),
                "neurons": int(self.n_neurons[i]), "connections": int(self.n_conns[i]),
                **self.senses.rays(w, i)}

    def inspect(self, i, weights=True):
        d = self.brains.inspect(i, weights)
        d["power"] = round(float(self.world.power(self.brains.out[i, 0])), 3)      # share of full thrust
        return d

    def lineage(self):
        """Every individual born so far (newcomers too, parent -1), one row each, in uid order.
        Columns as LINEAGE; eye is the eye gene × 1000."""
        if not self._lineage:
            return np.zeros((0, len(LINEAGE)), np.int64)
        if len(self._lineage) > 1:
            self._lineage = [np.concatenate(self._lineage)]
        lin = self._lineage[0]
        if self._deaths:
            dead = np.concatenate(self._deaths)
            lin[dead[:, 0], LINEAGE.index("died")] = dead[:, 1]
            self._deaths = []
        return lin

    # ---------------------------------------------------------------- persistence
    def save(self, path):
        al = np.flatnonzero(self.world.alive)
        np.savez_compressed(path, config=json.dumps(to_dict(self.cfg)), tick=self.world.tick,
                            generation=self.generation[al], uid=self.uid[al], next_uid=self.next_uid, name=self.name,
                            lineage=self.lineage(), gained=self.world.gained[al], **self.genomes.export(al))

    @classmethod
    def load(cls, path):
        """Rebuild an ecosystem (with the saved settings) seeded with the saved genomes."""
        d = np.load(path)
        eco = cls.__new__(cls)
        saved = json.loads(str(d["config"]))
        cfg = from_dict(saved)
        cfg.ecology.initial = 0
        old = f"{path} was saved with an older eye and its brains are wired for that, so it can't be loaded"
        if "name" not in d.files:
            raise SystemExit(old)
        eco.__init__(cfg, str(d["name"]))
        if d["W_ih"].shape[1] != eco.senses.dim:
            raise SystemExit(old)
        n = min(len(d["neuron"]), eco.world.N)
        idx = np.arange(n)
        genes = {k: d[k][:n] for k in d.files if k not in EXTRA}
        eco.genomes.load(idx, genes, cfg.world.max_energy)
        eco.world.spawn(idx)
        eco.world.tick = int(d["tick"])
        eco._register(idx, record=False)        # carry on the family history where it left off
        eco.uid[idx] = d["uid"][:n]
        eco.parent_uid[idx] = d["lineage"][eco.uid[idx], 1]
        eco.next_uid = int(d["next_uid"])
        eco._lineage = [d["lineage"]]
        eco.generation[idx] = d["generation"][:n]
        return eco
