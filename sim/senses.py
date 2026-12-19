"""Perception: turns the world state into each swimmer's input vector.

Input layout (channel-major, so it maps directly onto the inspector's
"retina" pictures):

    [ food  × K sensors | swimmer × K | obstacle × K | (size × K) | proprioception × 5 ]

Sensor k sits at row k // rays_h (0 = lowest, looking down) and column
k % rays_h (0 = leftmost). Each sensor reports only its nearest object, as a
closeness value 1 - distance/range in that object's channel. Rocks, walls,
seafloor and surface all share the obstacle channel.

The optional size channel says, for each sensor whose nearest object is a
swimmer, how heavy that swimmer is compared with the viewer:
tanh(log2(their mass / my mass)), so +0.76 = twice as heavy, -0.76 = half.
"""

import numpy as np

from .config import SensorConfig

CHANNELS = ("food", "swimmer", "obstacle")
SIZE = "size"
PROPRIO = ("energy", "speed", "pitch", "altitude", "climb")
FLOOR_MARCH = 16


def cone_sense(P, D, C, R, half, valid=None, which=False):
    """Distance to the nearest object surface visible inside each sensor cone.

    An object counts if any part of it falls inside the cone (its angular
    radius is added to the half-angle). No occlusion.
    P (n,3) origins, D (n,K,3) unit axes, C (M,3) centres, R scalar or (M,),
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
        h = np.deg2rad(cfg.fov_h_deg) / 2
        v = np.deg2rad(cfg.fov_v_deg) / 2
        A, B = np.meshgrid(np.linspace(-h, h, cfg.rays_h) if cfg.rays_h > 1 else [0.0],
                           np.linspace(-v, v, cfg.rays_v) if cfg.rays_v > 1 else [0.0])
        self.ray_yaw, self.ray_pitch = A.ravel(), B.ravel()
        self.K = self.ray_yaw.size
        self.channels = CHANNELS + ((SIZE,) if cfg.size_sense else ())
        self.dim = self.K * len(self.channels) + len(PROPRIO)
        # last reading per slot, for the viewer
        self.ray_t = np.full((capacity, self.K), np.inf)
        self.ray_type = np.full((capacity, self.K), -1)
        self.ray_dir = np.zeros((capacity, self.K, 3))

    def layout(self):
        return {"rays_h": self.cfg.rays_h, "rays_v": self.cfg.rays_v, "channels": list(self.channels),
                "proprio": list(PROPRIO), "n_inputs": self.dim, "range": self.cfg.ray_range}

    def directions(self, yaw, pitch):
        """(n,K,3) unit sensor axes in world space."""
        cp = np.cos(pitch)
        f = np.stack([cp * np.cos(yaw), np.sin(pitch), cp * np.sin(yaw)], -1)
        right = np.stack([-np.sin(yaw), np.zeros_like(yaw), np.cos(yaw)], -1)
        up = np.cross(right, f)
        ca, sa = np.cos(self.ray_yaw), np.sin(self.ray_yaw)
        cb, sb = np.cos(self.ray_pitch), np.sin(self.ray_pitch)
        return ((cb * ca)[None, :, None] * f[:, None, :]
                + (cb * sa)[None, :, None] * right[:, None, :]
                + sb[None, :, None] * up[:, None, :])

    def _boundary(self, world, P, D):
        """Distance to walls / surface (analytic) and seafloor (ray-marched)."""
        L, S = world.L, world.surface
        with np.errstate(divide="ignore", invalid="ignore"):
            def slab(axis, lo, hi):
                d, p = D[..., axis], P[:, None, axis]
                return np.where(d > 0, (hi - p) / d, np.where(d < 0, (lo - p) / d, np.inf))
            t = np.minimum(np.minimum(slab(0, -L, L), slab(2, -L, L)), slab(1, -np.inf, S))
        ts = np.linspace(0, self.cfg.ray_range, FLOOR_MARCH + 1)[1:]
        pts = P[:, None, None, :] + D[:, :, None, :] * ts[None, None, :, None]   # (n,K,S,3)
        below = pts[..., 1] < world.floor(pts[..., 0], pts[..., 2])
        t_floor = np.where(below.any(-1), ts[below.argmax(-1)] - 0.5 * (ts[1] - ts[0]), np.inf)
        return np.minimum(t, t_floor)

    def observe(self, world):
        cfg, wc = self.cfg, world.cfg
        obs = np.zeros((world.N, self.dim), np.float32)
        idx = np.flatnonzero(world.alive)
        n = idx.size
        if n == 0:
            return obs
        P = world.pos[idx]
        D = self.directions(world.yaw[idx], world.pitch[idx])
        half = np.deg2rad(cfg.cone_deg)
        radius = world.radius[idx]
        t_sw, who = cone_sense(P, D, P, radius, half, ~np.eye(n, dtype=bool), which=True)
        T = np.stack([
            cone_sense(P, D, world.food_pos, wc.food_radius, half, world.food_active[None, :]),
            t_sw,
            np.minimum(cone_sense(P, D, world.obs_pos, world.obs_r, half),
                       self._boundary(world, P, D)),
        ], axis=1)                                                  # (n,C,K)
        typ = T.argmin(1)
        tmin = T.min(1)
        prox = np.clip(1 - tmin / cfg.ray_range, 0, 1)
        retina = np.zeros_like(T)
        np.put_along_axis(retina, typ[:, None, :], prox[:, None, :], axis=1)
        if cfg.size_sense:
            m = world.mass[idx]
            rel = np.tanh(np.log2(m[who] / m[:, None]))                 # (n,K)
            size = np.where((typ == 1) & (prox > 0), rel, 0.0)
            retina = np.concatenate([retina, size[:, None, :]], axis=1)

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
        self.ray_t[idx] = np.minimum(tmin, cfg.ray_range)
        self.ray_type[idx] = np.where(prox > 0, typ, -1)
        self.ray_dir[idx] = D
        return obs

    def rays(self, world, i):
        ends = world.pos[i][None, :] + self.ray_dir[i] * self.ray_t[i][:, None]
        return {"rays_end": np.round(ends, 2).ravel().tolist(), "rays_type": self.ray_type[i].tolist()}
