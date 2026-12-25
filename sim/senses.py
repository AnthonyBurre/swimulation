"""Perception: turns the world state into each swimmer's input vector.

Input layout (the first part maps directly onto the inspector's "retina"
picture):

    [ shadow × K sensors | proprioception × 5 ]

Sensor k sits at row k // rays_h (0 = lowest, looking down) and column
k % rays_h (0 = leftmost).

    shadow     how much darker the cone is than open water would be in that direction:
               share / (share + 0.1), where share is the part of the light blocked. 0 for
               open water, and for anything that blocks less than 1%; near 1 for darkness

Like a real retina, the eye adapts to the light around it: it reports contrast, not
brightness, and is most sensitive to faint contrast. (Without this, the same wiring got very
different input by day and by night, and no population lasted.) Whatever is in view darkens
its cone, by the share of the cone it fills, and fades into the water with distance (to 5% at
the sight range). So a small thing nearby can look just like a big one far off: working out
what is there is left to the brain. The surface is where the light comes from, so it casts no
shadow. Sight range shrinks towards night and with depth (see dimming).

Nothing says "this is food" or "this is a swimmer".

The eye's shape is inherited. Each swimmer's eye gene scales its field of
view and its cone width together, like the focal length of a lens: above 1 is
wide-angle, below 1 telephoto. Narrower eyes see farther (sight range ∝
eye ^ -senses.zoom_range_exp). The number of sensors never changes.
"""

import numpy as np

from .config import SensorConfig

CHANNELS = ("shadow",)      # what each cone reports
PROPRIO = ("energy", "speed", "pitch", "altitude", "climb")
FLOOR_MARCH = 16
MAX_CONE_DEG = 85.0
HAZE = 3.0                  # contrast fades by e^-this over the sight range, to about 5%
HALF_CONTRAST = 0.1         # the share of light blocked that gives half the strongest reading
FAINTEST = 0.01             # a cone that loses less light than this reads 0
HALF_LIGHT = 0.3            # how soon brighter light stops helping: higher means dim water cuts sight more


def eye_limits(cfg: SensorConfig):
    """Smallest and largest allowed eye gene: the configured range, further limited so the
    field of view stays within 360° × 180° and cones stay under MAX_CONE_DEG."""
    hi = min(cfg.eye_max, 360 / cfg.fov_h_deg, 180 / max(cfg.fov_v_deg, 1e-9), MAX_CONE_DEG / cfg.cone_deg)
    lo = min(cfg.eye_min, hi)
    return lo, hi


def dimming(light):
    """Sight range as a fraction of its best, in light from 0 to 1. The square of the range grows with
    light and levels off when it is bright, as in Aksnes & Utne's (1997) model of fish vision."""
    return np.sqrt(light / (light + HALF_LIGHT) * (1 + HALF_LIGHT))


def in_sight(P, C, R, sight, skip=None):
    """Pairs of viewer and object within sight, sorted by viewer: viewer index, object index, distance to
    the object's surface, its angular radius, the direction to it, and where each viewer's pairs start and end."""
    d2 = (P ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None] - 2 * P @ C.T
    near = d2 < (sight[:, None] + R[None] + 1e-3) ** 2     # a little slack for rounding
    if skip is not None:
        near[np.arange(len(P)), skip] = False
    v, o = np.nonzero(near)
    oc = C[o] - P[v]
    dist = np.linalg.norm(oc, axis=1) + 1e-9
    cuts = np.flatnonzero(np.r_[True, v[1:] != v[:-1], True]) if v.size else np.zeros(1, int)
    return v, o, np.maximum(dist - R[o], 0.0), np.arcsin(np.clip(R[o] / dist, 0, 1)), oc / dist[:, None], cuts


def cone_light(P, D, C, R, half, sight, wall, skip=None):
    """How much of the background light gets through to each sensor cone (n,K), and what blocks most of it:
    (distance, index, share blocked), each (n,K). Every object in view counts, by the share of the cone it
    covers, fading with distance. `wall` (n,K) is the distance to whatever fills the cone behind them all."""
    n, K = D.shape[:2]
    haze = HAZE / sight[:, None]
    most = np.where(wall < sight[:, None], np.exp(-haze * wall), 0.0)
    through, best, which = 1 - most, wall.copy(), np.full((n, K), -1)
    v, o, surf, ang_r, toward, cuts = in_sight(P, C, R, sight, skip)
    for s, e in zip(cuts[:-1], cuts[1:]):
        i = v[s]
        off = np.arccos(np.clip(toward[s:e] @ D[i].T, -1, 1))          # angle from each cone's axis (m,K)
        a, b = half[i], ang_r[s:e, None]
        x = np.clip((a + b - off) / (2 * np.minimum(a, b)), 0, 1)      # 0: outside the cone, 1: all the overlap there can be
        cover = np.minimum(1, b / a) ** 2 * x * x * (3 - 2 * x)
        block = cover * np.exp(-haze[i] * surf[s:e, None]) * (surf[s:e, None] < sight[i])
        through[i] *= np.prod(1 - block, axis=0)
        j = block.argmax(0)
        top = block[j, np.arange(K)]
        new = top > most[i]
        most[i][new], best[i][new], which[i][new] = top[new], surf[s:e][j][new], o[s:e][j][new]
    return through, best, which, most


class Senses:
    def __init__(self, cfg: SensorConfig, capacity: int):
        self.cfg = cfg
        # sensor grid in units of the half field of view (-1 .. 1), scaled per swimmer by its eye
        A, B = np.meshgrid(np.linspace(-1, 1, cfg.rays_h) if cfg.rays_h > 1 else [0.0],
                           np.linspace(-1, 1, cfg.rays_v) if cfg.rays_v > 1 else [0.0])
        self.u_yaw, self.u_pitch = A.ravel(), B.ravel()
        self.K = self.u_yaw.size
        self.channels = CHANNELS
        self.dim = self.K * len(CHANNELS) + len(PROPRIO)
        self.eye = np.ones(capacity)                  # eye gene per slot (set by ecology at birth)
        # last reading per slot, for the viewer
        self.ray_t = np.full((capacity, self.K), np.inf)
        self.ray_type = np.full((capacity, self.K), -1)
        self.ray_dir = np.zeros((capacity, self.K, 3))

    def layout(self):
        return {"rays_h": self.cfg.rays_h, "rays_v": self.cfg.rays_v, "channels": list(self.channels),
                "proprio": list(PROPRIO), "n_inputs": self.dim, "range": self.cfg.ray_range}

    def optics(self, eye):
        """Field of view (h, v) and cone half-angle in radians, and sight range, for eye genes."""
        c = self.cfg
        eye = np.clip(eye, *eye_limits(c))
        return (np.deg2rad(c.fov_h_deg) / 2 * eye, np.deg2rad(c.fov_v_deg) / 2 * eye,
                np.deg2rad(c.cone_deg) * eye, c.ray_range * eye ** -c.zoom_range_exp)

    def directions(self, yaw, pitch, half_h, half_v):
        """(n,K,3) unit sensor axes in world space."""
        cp = np.cos(pitch)
        f = np.stack([cp * np.cos(yaw), np.sin(pitch), cp * np.sin(yaw)], -1)
        right = np.stack([-np.sin(yaw), np.zeros_like(yaw), np.cos(yaw)], -1)
        up = np.cross(right, f)
        a = self.u_yaw[None, :] * half_h[:, None]                    # (n,K)
        b = self.u_pitch[None, :] * half_v[:, None]
        ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
        return ((cb * ca)[..., None] * f[:, None, :] + (cb * sa)[..., None] * right[:, None, :]
                + sb[..., None] * up[:, None, :])

    def _boundary(self, world, P, D, sight):
        """Distance to walls (analytic) and seafloor (ray-marched out to each viewer's sight)."""
        L = world.L
        with np.errstate(divide="ignore", invalid="ignore"):
            def slab(axis, lo, hi):
                d, p = D[..., axis], P[:, None, axis]
                return np.where(d > 0, (hi - p) / d, np.where(d < 0, (lo - p) / d, np.inf))
            t = np.minimum(slab(0, -L, L), slab(2, -L, L))
        # march only the sensors that dip as low as the highest possible hill, and look up the floor
        # only at the points down there
        peak = abs(world.cfg.floor_amp) + 1e-9
        i, k = np.nonzero(P[:, None, 1] + np.minimum(D[..., 1], 0) * sight[:, None] < peak)
        ts = sight[i][:, None] * np.linspace(0, 1, FLOOR_MARCH + 1)[None, 1:]       # (m,S)
        pts = P[i][:, None, :] + D[i, k][:, None, :] * ts[..., None]                # (m,S,3)
        below = pts[..., 1] < peak
        x, y, z = pts[below].T
        below[below] = y < world.floor(x, z)
        first = ts[np.arange(i.size), below.argmax(1)] - 0.5 * (sight[i] / FLOOR_MARCH)
        t[i, k] = np.minimum(t[i, k], np.where(below.any(1), first, np.inf))
        return t

    def observe(self, world, who=None):
        """Inputs for the living swimmers in the mask `who` (default: all of them); zeros for the rest."""
        cfg, wc = self.cfg, world.cfg
        obs = np.zeros((world.N, self.dim), np.float32)
        al = np.flatnonzero(world.alive)
        idx = al if who is None else np.flatnonzero(world.alive & who)
        n = idx.size
        if n == 0:
            return obs
        P = world.pos[idx]
        half_h, half_v, half, sight = self.optics(self.eye[idx])
        lit = self._lit(world, P, sight)                            # how far they can see right now
        D = self.directions(world.yaw[idx], world.pitch[idx], half_h, half_v)
        # plankton, then swimmers, then boulders, all in one look; walls and floor after
        food = world.food_pos[world.food_active]
        F, A = len(food), len(al)
        C = np.concatenate([food, world.pos[al], world.obs_pos])
        R = np.concatenate([world.food_r[world.food_active], world.radius[al], world.obs_r])
        me = F + np.searchsorted(al, idx)
        kind = lambda o: np.digitize(o, (F, F + A))                 # 0 plankton, 1 swimmer, 2 obstacle
        wall = self._boundary(world, P, D, lit)
        through, tmin, o, blocked = cone_light(P, D, C, R, half, lit, wall, skip=me)
        shade = 1 - through
        retina = np.where(shade < FAINTEST, 0.0, shade / (shade + HALF_CONTRAST))
        typ, visible = np.where(o < 0, 2, kind(o)), blocked > 0.01

        floor_here = world.floor(P[:, 0], P[:, 2])
        lowest = world.floor(world.pos[al, 0], world.pos[al, 2]).min()
        altitude = (P[:, 1] - floor_here) / max(world.surface - lowest, 1)
        vel = world.vel[idx]
        vmax = world.max_speed
        proprio = np.stack([world.energy[idx] / world.cap[idx],
                            np.linalg.norm(vel, axis=1) / vmax,
                            np.sin(world.pitch[idx]),
                            np.clip(altitude, 0, 1),
                            vel[:, 1] / vmax], axis=-1)
        obs[idx] = np.concatenate([retina, proprio], axis=1)
        self.ray_t[idx] = np.minimum(tmin, lit[:, None])
        self.ray_type[idx] = np.where(visible, typ, -1)
        self.ray_dir[idx] = D
        return obs

    def _lit(self, world, P, sight):
        """Sight ranges at these positions, in the light there is."""
        return sight * dimming(world.light(P[:, 1]))

    def eye_info(self, i, world=None):
        """Slot i's eye: gene, field of view in degrees (h, v) and sight range (in the light around it, given the world)."""
        h, v, _, sight = self.optics(self.eye[i:i + 1])
        if world is not None:
            sight = self._lit(world, world.pos[i:i + 1], sight)
        return {"eye": round(float(np.clip(self.eye[i], *eye_limits(self.cfg))), 2),
                "eye_deg": [round(float(np.rad2deg(2 * h[0]))), round(float(np.rad2deg(2 * v[0])))],
                "sight": round(float(sight[0]), 1)}

    def rays(self, world, i):
        ends = world.pos[i][None, :] + self.ray_dir[i] * self.ray_t[i][:, None]
        return {"rays_end": np.round(ends, 2).ravel().tolist(), "rays_type": self.ray_type[i].tolist(),
                **self.eye_info(i, world)}
