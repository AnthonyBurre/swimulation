"""The physical world: water, seafloor, boulders, currents, plankton and bodies.

This module knows nothing about brains, senses or reproduction. It moves bodies
according to motor commands, handles collisions, eating and energy, and reports
who starved.

Coordinates: x and z are horizontal, y is up. A body with yaw a and pitch p
faces (cos p cos a, sin p, cos p sin a). Every body lives in a fixed-size slot
array with an `alive` mask, so one numpy call steps everyone.
"""

import numpy as np

from .config import BodyConfig, PredationConfig, WorldConfig

MOTORS = ("thrust", "yaw", "pitch")
ANIMAL_ENERGY = 2.0         # energy in an animal plankton, relative to an alga
ANIMAL_MASS = 4.0           # how heavy it is, relative to an alga: sets how big a shadow it casts
MOONLIGHT = 0.03            # light at the surface at midnight, relative to noon


def forward(yaw, pitch):
    cp = np.cos(pitch)
    return np.stack([cp * np.cos(yaw), np.sin(pitch), cp * np.sin(yaw)], axis=-1)


class World:
    def __init__(self, cfg: WorldConfig, capacity: int, rng: np.random.Generator,
                 body: BodyConfig | None = None, predation: PredationConfig | None = None):
        self.cfg = cfg
        self.body = body or BodyConfig()
        self.pred = predation or PredationConfig()
        self.N = capacity
        self.rng = rng
        self.L = cfg.size / 2
        self.surface = cfg.depth
        layout = np.random.default_rng(cfg.seed)  # layout is fixed per world seed
        self._make_floor(layout)
        self._make_obstacles(layout)
        self.cur_phase = layout.uniform(0, 2 * np.pi, 3)
        self.patches = np.column_stack([              # bloom centres
            layout.uniform(-self.L * 0.7, self.L * 0.7, cfg.food_patches),
            layout.uniform(0.25 * cfg.depth, 0.8 * cfg.depth, cfg.food_patches),
            layout.uniform(-self.L * 0.7, self.L * 0.7, cfg.food_patches)])

        N = capacity
        self.pos = np.zeros((N, 3))
        self.vel = np.zeros((N, 3))
        self.yaw = np.zeros(N)
        self.pitch = np.zeros(N)
        self.spin = np.zeros((N, 2))                 # yaw and pitch rate
        self.energy = np.zeros(N)
        self.alive = np.zeros(N, bool)
        self.age = np.zeros(N, np.int64)
        self.food_eaten = np.zeros(N, np.int64)
        self.kills = np.zeros(N, np.int64)           # swimmers this one has eaten
        self.gained = np.zeros((N, 2))               # lifetime energy from plankton, from prey
        self.cap = np.full(N, float(cfg.max_energy))  # energy capacity (from the genome)
        self.mass = np.ones(N)                       # relative to a standard newcomer (set by ecology)
        self.eaten = np.zeros(N, bool)               # eaten by a predator this tick
        self.color = np.full((N, 3), 0.8)

        self.food_pos = np.zeros((cfg.n_food, 3))
        self.food_active = np.zeros(cfg.n_food, bool)
        self.animal = np.arange(cfg.n_food) < round(cfg.animal_share * cfg.n_food)   # which slots hold animals, not algae
        share = self.animal.mean()                   # richer animals make for poorer algae: the average stays put
        self.food_kind_value = np.where(self.animal, ANIMAL_ENERGY, 1.0) / (1 + share * (ANIMAL_ENERGY - 1))
        # food_radius is midway between the two (their geometric mean)
        side = np.cbrt(ANIMAL_MASS) ** 0.5
        self.food_r = cfg.food_radius * np.where(self.animal, side, 1 / side)
        self.tick = 0
        self.reset_food()

    @property
    def max_speed(self):
        """Top speed of a standard-mass swimmer."""
        return self.cfg.thrust_accel / self.cfg.drag

    @property
    def scale(self):
        """Linear size relative to a standard swimmer: mass ** (1/3)."""
        return np.cbrt(self.mass)

    @property
    def radius(self):
        return self.cfg.agent_radius * self.scale

    # ---------------------------------------------------------------- layout
    def _make_floor(self, rng):
        waves = []
        for _ in range(5):
            wavelength = rng.uniform(25, 80)
            ang = rng.uniform(0, 2 * np.pi)
            k = 2 * np.pi / wavelength
            waves.append((rng.uniform(0.4, 1.0), k * np.cos(ang), k * np.sin(ang), rng.uniform(0, 2 * np.pi)))
        total = sum(w[0] for w in waves)
        self.waves = [(a / total, kx, kz, p) for a, kx, kz, p in waves]

    def floor(self, x, z):
        h = 0.0
        for a, kx, kz, p in self.waves:
            h = h + a * np.sin(kx * x + kz * z + p)
        return self.cfg.floor_amp * h

    def heightmap(self):
        g = np.linspace(-self.L, self.L, self.cfg.terrain_res + 1)
        X, Z = np.meshgrid(g, g)  # rows = z, cols = x
        return self.floor(X, Z)

    def _make_obstacles(self, rng):
        n = self.cfg.n_obstacles
        xz = rng.uniform(-self.L + 8, self.L - 8, (n, 2))
        r = rng.uniform(2.0, 6.0, n)
        y = self.floor(xz[:, 0], xz[:, 1]) + r * rng.uniform(0.1, 0.6, n)  # partly buried
        self.obs_pos = np.column_stack([xz[:, 0], y, xz[:, 1]])
        self.obs_r = r

    def current(self, p):
        """Divergence-free eddies in x/z plus gentle up/down welling."""
        k, A = 2 * np.pi / self.cfg.current_scale, self.cfg.current
        drift = self.tick * self.cfg.current_drift
        sx = k * p[..., 0] + self.cur_phase[0] + drift
        sz = k * p[..., 2] + self.cur_phase[1] - drift
        ux = A * np.sin(sx) * np.cos(sz)
        uz = -A * np.cos(sx) * np.sin(sz)
        uy = 0.3 * A * np.sin(k * (p[..., 0] + p[..., 2]) + self.cur_phase[2] + drift)
        return np.stack([ux, uy, uz], axis=-1)

    # Time of day depends only on the tick, so a loaded run picks up where it left off.
    def day(self, tick=None):
        """Angle of the day: dawn at 0, noon at a quarter turn, dusk at a half, midnight at three quarters.
        Algae are highest at noon and lowest at midnight; animal plankton the other way round."""
        return 2 * np.pi * (self.tick if tick is None else tick) / self.cfg.day_length

    def day_worth(self, animal=False):
        """What plankton is worth at this time of day, relative to its usual energy. Algae store
        energy all day and are richest at dusk; animals feed all night and are richest at dawn."""
        c = self.cfg
        if not c.day_rise:
            return 1.0
        fullness = np.cos(self.day()) * np.where(animal, 1, -1)
        return (c.day_sinking + c.day_rising) / 2 + (c.day_sinking - c.day_rising) / 2 * fullness

    def food_value(self, slots):
        """Energy in the plankton in these slots."""
        return self.cfg.food_energy * self.food_kind_value[slots] * self.day_worth(self.animal[slots])

    def light(self, y=None):
        """Daylight at height y (at the surface if not given), 0 to 1: brightest at noon, moonlight at
        midnight, equal at dawn and dusk, and fading with depth."""
        top = MOONLIGHT + (1 - MOONLIGHT) * (1 + np.sin(self.day())) / 2
        return top if y is None else top * np.exp(-2 * np.clip(self.surface - y, 0, None) / self.cfg.depth)

    def _inside_obstacle(self, p, margin):
        if len(self.obs_r) == 0:
            return np.zeros(len(p), bool)
        d = np.linalg.norm(p[:, None, :] - self.obs_pos[None], axis=-1)
        return (d < self.obs_r[None] + margin).any(axis=1)

    def clamp_water(self, p, margin):
        """Clip points into the water volume (inside walls, above floor, below surface)."""
        p[:, 0] = np.clip(p[:, 0], -self.L + margin, self.L - margin)
        p[:, 2] = np.clip(p[:, 2], -self.L + margin, self.L - margin)
        lo = self.floor(p[:, 0], p[:, 2]) + margin
        p[:, 1] = np.clip(p[:, 1], lo, self.surface - margin)
        return p

    def _free_points(self, n, sampler, margin):
        pts = self.clamp_water(sampler(n), margin)
        for _ in range(30):
            bad = self._inside_obstacle(pts, margin)
            if not bad.any():
                break
            pts[bad] = self.clamp_water(sampler(int(bad.sum())), margin)
        return pts

    def _uniform(self, n):
        m = self.cfg.agent_radius + 1
        xz = self.rng.uniform(-self.L + m, self.L - m, (n, 2))
        lo = self.floor(xz[:, 0], xz[:, 1]) + m
        y = lo + self.rng.random(n) * (self.surface - m - lo)
        return np.column_stack([xz[:, 0], y, xz[:, 1]])

    def _food_sampler(self, n):
        pts = self._uniform(n)
        if len(self.patches):
            use = self.rng.random(n) < self.cfg.patch_fraction
            k = int(use.sum())
            centres = self.patches[self.rng.integers(0, len(self.patches), k)]
            pts[use] = centres + self.rng.normal(0, self.cfg.patch_spread, (k, 3))
        return pts

    def reset_food(self):
        self.food_pos = self._free_points(self.cfg.n_food, self._food_sampler, self.cfg.food_radius + 0.3)
        self.food_active[:] = True
        self.day_shift = 0.0        # how far the daily rhythm has moved plankton from rest, see _migrate

    # ---------------------------------------------------------------- bodies
    def spawn(self, idx, pos=None, energy=None):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            return
        if pos is None:
            pos = self._free_points(idx.size, self._uniform, self.cfg.agent_radius + 0.2)
        else:
            pos = self.clamp_water(np.array(pos, dtype=float), self.cfg.agent_radius + 0.2)
        self.pos[idx] = pos
        self.vel[idx] = 0
        self.yaw[idx] = self.rng.uniform(-np.pi, np.pi, idx.size)
        self.pitch[idx] = self.rng.uniform(-0.3, 0.3, idx.size)
        self.spin[idx] = 0
        self.energy[idx] = self.cfg.start_energy if energy is None else energy
        self.alive[idx] = True
        self.age[idx] = 0
        self.food_eaten[idx] = 0
        self.kills[idx] = 0
        self.gained[idx] = 0

    def kill(self, mask):
        self.alive &= ~mask

    def power(self, thrust_motor):
        """Share of full thrust for a thrust motor output in [-1, 1]. Only a positive output swims:
        silent or inhibited, the swimmer drifts."""
        return np.clip(thrust_motor, 0, 1)

    def step(self, motors, upkeep=None):
        """motors (N,3) in [-1,1]: [thrust (see power), yaw rate, pitch rate].
        upkeep (N,) extra energy cost per tick (e.g. running a brain).
        Returns (food eaten per body, starved mask)."""
        cfg = self.cfg
        al = self.alive
        a = np.clip(motors, -1, 1)
        thrust = self.power(a[:, 0]) * al
        self.spin = (1 - cfg.turn_drag) * self.spin + cfg.turn_drag * (a[:, 1:3] * cfg.max_turn)
        self.yaw = np.where(al, self.yaw + self.spin[:, 0], self.yaw)
        self.yaw = (self.yaw + np.pi) % (2 * np.pi) - np.pi
        self.pitch = np.where(al, np.clip(self.pitch + self.spin[:, 1],
                                          -cfg.max_pitch, cfg.max_pitch), self.pitch)

        # fluid: relax toward the local water velocity, plus swimming thrust (heavier = less acceleration)
        b = self.body
        push = (thrust * cfg.thrust_accel) * self.mass ** -b.accel_exp
        f = forward(self.yaw, self.pitch)
        vel = self.vel + cfg.drag * (self.current(self.pos) - self.vel) + push[:, None] * f
        new, vel = self._collide(self.pos + vel, vel, self.radius)
        self.pos = np.where(al[:, None], new, self.pos)
        self.vel = np.where(al[:, None], vel, 0.0)

        effort = cfg.move_cost * thrust ** 2 + cfg.turn_cost * (a[:, 1:3] ** 2).sum(1)
        cost = (cfg.base_cost + effort) * self.mass ** b.metabolic_exp
        if upkeep is not None:
            cost = cost + upkeep
        self.energy -= cost * al
        self.eaten[:] = False
        if self.pred.enabled:
            self._hunt()
        ate = self._eat()
        self.energy = np.minimum(self.energy, self.cap)
        self._drift_food()
        self._regrow()

        starved = al & ~(self.energy > 0)   # also catches NaN
        self.alive &= ~starved
        self.age += self.alive
        self.tick += 1
        return ate, starved

    def _collide(self, p, v, r):
        """r: (N,) body radii."""
        L, S = self.L, self.surface
        for axis in (0, 2):
            hit = np.abs(p[:, axis]) > L - r
            p[:, axis] = np.clip(p[:, axis], -L + r, L - r)
            v[hit, axis] = 0
        top = p[:, 1] > S - r
        p[top, 1] = (S - r)[top]
        v[top, 1] = np.minimum(v[top, 1], 0)
        lo = self.floor(p[:, 0], p[:, 2]) + r
        bottom = p[:, 1] < lo
        p[bottom, 1] = lo[bottom]
        v[bottom, 1] = np.maximum(v[bottom, 1], 0)
        if len(self.obs_r):
            diff = p[:, None, :] - self.obs_pos[None]                 # (N,O,3)
            dist = np.linalg.norm(diff, axis=-1, keepdims=True) + 1e-9
            normal = diff / dist
            pen = (self.obs_r[None, :, None] + r[:, None, None]) - dist
            inside = pen > 0
            p = p + np.where(inside, normal * pen, 0).sum(axis=1)
            vn = (v[:, None, :] * normal).sum(-1, keepdims=True)      # velocity into the rock
            v = v - np.where(inside & (vn < 0), vn * normal, 0).sum(axis=1)
        return p, v

    def _eat(self):
        cfg = self.cfg
        ate = np.zeros(self.N, np.int64)
        fi = np.flatnonzero(self.food_active)
        ai = np.flatnonzero(self.alive)
        if fi.size == 0 or ai.size == 0:
            return ate
        d2 = ((self.pos[ai, None, :] - self.food_pos[None, fi, :]) ** 2).sum(-1)  # (A,F)
        nearest = d2.argmin(axis=0)
        reach = cfg.eat_reach * self.scale[ai]                                    # bigger body, bigger mouth
        hit = d2[nearest, np.arange(fi.size)] < reach[nearest] ** 2
        if hit.any():
            eater = ai[nearest[hit]]
            ate = np.bincount(eater, minlength=self.N)
            gain = np.bincount(eater, self.food_value(fi[hit]), minlength=self.N)
            self.energy += gain
            self.food_eaten += ate
            self.gained[:, 0] += gain
            self.food_active[fi[hit]] = False
        return ate

    def _hunt(self):
        """Any swimmer at least `size_ratio` times heavier than a neighbour within biting range eats
        it, gaining part of its stored energy and body tissue. Each prey goes to its nearest eligible
        predator; a swimmer that is itself eaten this tick gets nothing."""
        pc = self.pred
        ai = np.flatnonzero(self.alive)
        if ai.size < 2:
            return
        m, r = self.mass[ai], self.radius[ai]
        d = np.linalg.norm(self.pos[ai, None, :] - self.pos[None, ai, :], axis=-1)   # (pred, prey)
        can = ((m[:, None] >= pc.size_ratio * m[None, :])
               & (d < r[:, None] + r[None, :] + pc.reach)
               & (self.age[ai] >= pc.grace)[None, :])
        dd = np.where(can, d, np.inf)
        hunter = dd.argmin(axis=0)
        caught = np.isfinite(dd[hunter, np.arange(ai.size)])
        if not caught.any():
            return
        caught &= ~caught[hunter]          # predators that are eaten themselves don't get their meal
        prey, pred = ai[caught], ai[hunter[caught]]
        gain = pc.efficiency * (np.maximum(self.energy[prey], 0) + pc.tissue_energy * self.mass[prey])
        np.add.at(self.energy, pred, gain)
        np.add.at(self.kills, pred, 1)
        np.add.at(self.gained[:, 1], pred, gain)
        self.alive[prey] = False
        self.eaten[prey] = True

    def _drift_food(self):
        self.food_pos = self.clamp_water(self.food_pos + self.current(self.food_pos), self.cfg.food_radius)
        self._migrate()

    def _migrate(self):
        """The daily rise and fall. Shifting the log-odds of each plankton's relative height moves each
        kind together but slows them near the surface and floor, so none pile up there, and a full day
        brings each one back to where it began. Moving by what is left between the shift so far and the
        one due now also puts plankton right after a load, or when a day setting changes mid-day."""
        r = self.cfg.day_rise
        due = float(np.log((1 + r) / (1 - r)) * np.sin(self.day(self.tick + 1)))
        self.food_pos = self._lift(self.food_pos, due - self.day_shift, self.animal)
        self.day_shift = due

    def _lift(self, p, shift, animal):
        """Points moved up by a daily shift (down, for animal plankton)."""
        m = self.cfg.food_radius
        lo = self.floor(p[:, 0], p[:, 2]) + m
        span = self.surface - m - lo
        h = np.clip((p[:, 1] - lo) / span, 1e-3, 1 - 1e-3)
        p[:, 1] = lo + span / (1 + (1 / h - 1) * np.exp(np.where(animal, shift, -shift)))
        return p

    def _bud(self):
        """Living plankton: new ones grow beside the ones still there, so grazed-out water stays
        empty until its neighbours spread back in. Growth slows as a plankton's surroundings fill
        up, and a few arrive from outside so that plankton can't die out for good."""
        c, rng = self.cfg, self.rng
        live = np.flatnonzero(self.food_active)
        p = self.food_pos[live]
        sq = (p ** 2).sum(1)
        near = (sq[:, None] + sq[None] - 2 * p @ p.T < c.crowd_radius ** 2).sum(1) - 1     # not itself
        rate = c.food_bud * np.clip(1 - near / c.food_crowd, 0, 1)
        budding = live[rng.random(live.size) < rate]
        for kind in np.unique(self.animal):          # each kind grows from its own
            parents = budding[self.animal[budding] == kind]
            free = np.flatnonzero(~self.food_active & (self.animal == kind))
            new = np.concatenate([self.food_pos[parents] + rng.normal(0, c.food_bud_spread, (parents.size, 3)),
                                  self._uniform(rng.poisson(c.food_arrivals * (self.animal == kind).mean()))])
            new = self.clamp_water(new, c.food_radius + 0.3)
            new = rng.permutation(new[~self._inside_obstacle(new, c.food_radius + 0.3)])[:free.size]
            self.food_pos[free[:len(new)]] = new
            self.food_active[free[:len(new)]] = True

    def _regrow(self):
        if self.cfg.food_growth == "living":
            return self._bud()
        grow = (~self.food_active) & (self.rng.random(self.cfg.n_food) < self.cfg.food_regrow)
        k = int(grow.sum())
        if k:
            new = self._free_points(k, self._food_sampler, self.cfg.food_radius + 0.3)
            # where that spot's plankton is at this time of day
            self.food_pos[grow] = self._lift(new, self.day_shift, self.animal[grow])
            self.food_active[grow] = True

    # ---------------------------------------------------------------- viewer
    def static_info(self):
        return {
            "size": self.cfg.size,
            "surface": self.surface,
            "res": self.cfg.terrain_res,
            "heights": np.round(self.heightmap(), 3).ravel().tolist(),
            "obstacles": np.round(np.column_stack([self.obs_pos, self.obs_r]), 3).tolist(),
            "capacity": self.N,
            "n_food": self.cfg.n_food,
            "agent_radius": self.cfg.agent_radius,   # of a standard-mass swimmer
            "food_radius": self.cfg.food_radius,
        }

    def dynamic_info(self):
        idx = np.flatnonzero(self.alive)
        agents = np.column_stack([idx, self.pos[idx], self.yaw[idx], self.pitch[idx],
                                  self.energy[idx] / self.cap[idx], self.color[idx], self.scale[idx]])
        slots = np.flatnonzero(self.food_active)
        food = self.food_pos[slots]
        return {"agents": np.round(agents, 2).ravel().tolist(), "food": np.round(food, 2).ravel().tolist(),
                "food_value": np.round(self.food_value(slots) / self.cfg.food_energy, 2).tolist(),   # 1 = the energy setting
                "animals": int(self.animal[slots].sum()),      # they come first in the list
                "light": round(float(self.light()), 3)}
