"""Perception: turns the world state into each swimmer's input vector.

Input layout (channel-major, so it maps directly onto the inspector's
"retina" pictures):

    [ closeness × K sensors | size × K | proprioception × 5 ]

Sensor k sits at row k // rays_h (0 = lowest, looking down) and column
k % rays_h (0 = leftmost). Each sensor reports only the nearest thing inside
its cone, and two facts about it:

    closeness  1 - distance/range, 0 if nothing is in range
    size       how heavy it is compared with the viewer, tanh(log2(ratio) / 2):
               0 = my size, +0.46 = twice as heavy, -0.46 = half,
               about -0.97 for plankton (see senses.food_mass), and +1 for rocks,
               walls, seafloor and surface. 0 when nothing is in range

Nothing says "this is food" or "this is a swimmer": plankton, prey, rivals,
predators and rocks differ only in how big they are, so evolution has to
work out what each size means for a body like its own.

The eye's shape is inherited. Each swimmer's eye gene scales its field of
view and its cone width together, like the focal length of a lens: above 1 is
wide-angle, below 1 telephoto. Narrower eyes see farther (sight range ∝
eye ^ -senses.zoom_range_exp). The number of sensors never changes.
"""

import numpy as np

from .config import SensorConfig

CHANNELS = ("closeness", "size")
PROPRIO = ("energy", "speed", "pitch", "altitude", "climb")
FLOOR_MARCH = 16
SIZE_OCTAVES = 2.0          # mass doublings per unit of tanh's argument on the size channel
MAX_CONE_DEG = 85.0


def eye_limits(cfg: SensorConfig):
    """Smallest and largest allowed eye gene: the configured range, further limited so the
    field of view stays within 360° × 180° and cones stay under MAX_CONE_DEG."""
    hi = min(cfg.eye_max, 360 / cfg.fov_h_deg, 180 / max(cfg.fov_v_deg, 1e-9), MAX_CONE_DEG / cfg.cone_deg)
    lo = min(cfg.eye_min, hi)
    return lo, hi


def cone_sense(P, D, C, R, half, valid=None, which=False):
    """Distance to the nearest object surface visible inside each sensor cone.

    An object counts if any part of it falls inside the cone (its angular
    radius is added to the half-angle). No occlusion.
    P (n,3) origins, D (n,K,3) unit axes, C (M,3) centres, R scalar or (M,),
    half: cone half-angle, scalar or (n,) one per viewer,
    valid: optional mask broadcastable to (n,M). Returns (n,K), inf if nothing;
    with which=True also the index of the nearest object per cone (n,K).
    """
    n, K = D.shape[:2]
    if len(C) == 0 or n == 0:
        t = np.full((n, K), np.inf)
        return (t, np.zeros((n, K), np.int64)) if which else t
    oc = C[None, :, :] - P[:, None, :]                    # (n,M,3)
    dist = np.linalg.norm(oc, axis=-1) + 1e-9             # (n,M)
    R = np.broadcast_to(R, dist.shape[1:])[None, :]
    surf = np.maximum(dist - R, 0.0)
    ang_r = np.arcsin(np.clip(R / dist, 0, 1))
    half = np.asarray(half, float).reshape(-1, 1)
    thr = np.cos(np.minimum(half + ang_r, np.pi))
    cosang = np.einsum("nkd,nmd->nkm", D, oc / dist[..., None])
    seen = cosang > thr[:, None, :]
    if valid is not None:
        seen &= np.broadcast_to(valid, (n, len(C)))[:, None, :]
    dist_k = np.where(seen, surf[:, None, :], np.inf)
    if which:
        j = dist_k.argmin(axis=2)
        return np.take_along_axis(dist_k, j[..., None], 2)[..., 0], j
    return dist_k.min(axis=2)


class Senses:
    def __init__(self, cfg: SensorConfig, capacity: int):
        self.cfg = cfg
        # sensor grid in units of the half field of view (-1 .. 1), scaled per swimmer by its eye
        A, B = np.meshgrid(np.linspace(-1, 1, cfg.rays_h) if cfg.rays_h > 1 else [0.0],
                           np.linspace(-1, 1, cfg.rays_v) if cfg.rays_v > 1 else [0.0])
        self.u_yaw, self.u_pitch = A.ravel(), B.ravel()
        self.K = self.u_yaw.size
        self.channels = CHANNELS
        self.dim = self.K * len(self.channels) + len(PROPRIO)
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
        """Distance to walls / surface (analytic) and seafloor (ray-marched out to each viewer's sight)."""
        L, S = world.L, world.surface
        with np.errstate(divide="ignore", invalid="ignore"):
            def slab(axis, lo, hi):
                d, p = D[..., axis], P[:, None, axis]
                return np.where(d > 0, (hi - p) / d, np.where(d < 0, (lo - p) / d, np.inf))
            t = np.minimum(np.minimum(slab(0, -L, L), slab(2, -L, L)), slab(1, -np.inf, S))
        ts = sight[:, None] * np.linspace(0, 1, FLOOR_MARCH + 1)[None, 1:]           # (n,S)
        pts = P[:, None, None, :] + D[:, :, None, :] * ts[:, None, :, None]         # (n,K,S,3)
        below = pts[..., 1] < world.floor(pts[..., 0], pts[..., 2])
        first = np.take_along_axis(np.broadcast_to(ts[:, None, :], below.shape), below.argmax(-1)[..., None], -1)
        t_floor = np.where(below.any(-1), first[..., 0] - 0.5 * (sight[:, None] / FLOOR_MARCH), np.inf)
        return np.minimum(t, t_floor)

    def observe(self, world):
        cfg, wc = self.cfg, world.cfg
        obs = np.zeros((world.N, self.dim), np.float32)
        idx = np.flatnonzero(world.alive)
        n = idx.size
        if n == 0:
            return obs
        P = world.pos[idx]
        half_h, half_v, half, sight = self.optics(self.eye[idx])
        D = self.directions(world.yaw[idx], world.pitch[idx], half_h, half_v)
        t_sw, who = cone_sense(P, D, P, world.radius[idx], half, ~np.eye(n, dtype=bool), which=True)
        T = np.stack([
            cone_sense(P, D, world.food_pos, wc.food_radius, half, world.food_active[None, :]),
            t_sw,
            np.minimum(cone_sense(P, D, world.obs_pos, world.obs_r, half), self._boundary(world, P, D, sight)),
        ], axis=1)                                                  # (n,3,K): plankton, swimmer, obstacle
        typ = T.argmin(1)
        tmin = T.min(1)
        prox = np.clip(1 - tmin / sight[:, None], 0, 1)
        m = world.mass[idx][:, None]
        ratio = np.where(typ == 0, cfg.food_mass / m, np.where(typ == 1, world.mass[idx][who] / m, 1.0))
        size = np.where(typ == 2, 1.0, np.tanh(np.log2(ratio) / SIZE_OCTAVES))
        retina = np.stack([prox, np.where(prox > 0, size, 0.0)], axis=1)            # (n,2,K)

        floor_here = world.floor(P[:, 0], P[:, 2])
        altitude = (P[:, 1] - floor_here) / max(world.surface - floor_here.min(), 1)
        vel = world.vel[idx]
        vmax = world.max_speed
        proprio = np.stack([world.energy[idx] / world.cap[idx],
                            np.linalg.norm(vel, axis=1) / vmax,
                            np.sin(world.pitch[idx]),
                            np.clip(altitude, 0, 1),
                            vel[:, 1] / vmax], axis=-1)
        obs[idx] = np.concatenate([retina.reshape(n, -1), proprio], axis=1)
        self.ray_t[idx] = np.minimum(tmin, sight[:, None])
        self.ray_type[idx] = np.where(prox > 0, typ, -1)
        self.ray_dir[idx] = D
        return obs

    def eye_info(self, i):
        """Slot i's eye: gene, field of view in degrees (h, v) and sight range."""
        h, v, _, sight = self.optics(self.eye[i:i + 1])
        return {"eye": round(float(np.clip(self.eye[i], *eye_limits(self.cfg))), 2),
                "eye_deg": [round(float(np.rad2deg(2 * h[0]))), round(float(np.rad2deg(2 * v[0])))],
                "sight": round(float(sight[0]), 1)}

    def rays(self, world, i):
        ends = world.pos[i][None, :] + self.ray_dir[i] * self.ray_t[i][:, None]
        return {"rays_end": np.round(ends, 2).ravel().tolist(), "rays_type": self.ray_type[i].tolist(),
                **self.eye_info(i)}
