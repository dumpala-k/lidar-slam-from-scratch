"""Procedural urban world + spinning multi-beam LiDAR simulator.

Gives us perfect ground truth so every day's improvement can be *measured*,
before we move to real data (KITTI) on Day 4.

World:   ground plane, axis-aligned buildings, vertical cylinders (poles / trees)
Sensor:  HDL-64-like: 64 beams from -24.8 deg to +2 deg, configurable azimuth bins,
         Gaussian range noise, random dropout, max range.
Motion:  a closed loop around a city block (so Day 5 loop closure has something to close).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import se3, yaw_matrix


@dataclass
class World:
    box_min: np.ndarray  # (M, 3)
    box_max: np.ndarray  # (M, 3)
    cyl_xy: np.ndarray  # (C, 2)
    cyl_r: np.ndarray  # (C,)
    cyl_h: np.ndarray  # (C,)


@dataclass
class LidarConfig:
    n_beams: int = 64
    fov_up_deg: float = 2.0
    fov_down_deg: float = -24.8
    n_azimuth: int = 900
    max_range: float = 80.0
    min_range: float = 2.0
    range_noise: float = 0.02
    dropout: float = 0.05
    mount_height: float = 1.73


def make_city(seed: int = 0, block: float = 120.0, road_half_width: float = 7.0) -> World:
    """Buildings around a square loop road of side `block`, plus poles along the curbs."""
    rng = np.random.default_rng(seed)
    mins, maxs = [], []
    lo, hi = -block / 2, block / 2
    margin = road_half_width + 1.5

    def place(x0, x1, y0, y1):
        # one building with random setback / height inside the given footprint
        h = rng.uniform(6.0, 25.0)
        mins.append([x0, y0, 0.0])
        maxs.append([x1, y1, h])

    # Outer ring and inner ring of buildings along each side of the road loop.
    for side in range(4):
        t = lo + margin
        while t < hi - margin:
            length = rng.uniform(8.0, 20.0)
            gap = rng.uniform(2.0, 8.0)
            a, b = t, min(t + length, hi - margin)
            depth_out = rng.uniform(8.0, 15.0)
            depth_in = rng.uniform(8.0, 15.0)
            if side == 0:  # bottom road y = lo
                place(a, b, lo - margin - depth_out, lo - margin)
                if lo + margin + depth_in < 0:
                    place(a, b, lo + margin, lo + margin + depth_in)
            elif side == 1:  # right road x = hi
                place(hi + margin, hi + margin + depth_out, a, b)
                place(hi - margin - depth_in, hi - margin, a, b)
            elif side == 2:  # top road y = hi
                place(a, b, hi + margin, hi + margin + depth_out)
                place(a, b, hi - margin - depth_in, hi - margin)
            else:  # left road x = lo
                place(lo - margin - depth_out, lo - margin, a, b)
                place(lo + margin, lo + margin + depth_in, a, b)
            t = b + gap

    # Poles / trees along the curbs (strong vertical features).
    cyl_xy, cyl_r, cyl_h = [], [], []
    for _ in range(140):
        side = rng.integers(4)
        s = rng.uniform(lo, hi)
        off = (road_half_width + 0.6) * rng.choice([-1, 1])
        if side == 0:
            xy = (s, lo + off)
        elif side == 1:
            xy = (hi + off, s)
        elif side == 2:
            xy = (s, hi + off)
        else:
            xy = (lo + off, s)
        cyl_xy.append(xy)
        cyl_r.append(rng.uniform(0.1, 0.5))
        cyl_h.append(rng.uniform(3.0, 9.0))

    return World(
        np.asarray(mins, float), np.asarray(maxs, float),
        np.asarray(cyl_xy, float), np.asarray(cyl_r, float), np.asarray(cyl_h, float),
    )


def loop_trajectory(n_frames: int = 400, block: float = 120.0, corner_radius: float = 12.0,
                    laps: float = 1.15, seed: int = 0, ramp_frames: int = 30,
                    jitter_deg: float = 0.1) -> np.ndarray:
    """Smooth rounded-square loop (slightly more than one lap => revisits the start).

    The vehicle starts at rest and accelerates smoothly to cruise speed over `ramp_frames`, as in
    real recordings. `ramp_frames=0` starts at full speed, which makes the cold start degenerate
    for point-to-point ICP (see README, Day 2).

    `jitter_deg` adds suspension vibration: AR(1) pitch/roll noise (std in degrees, correlation 0.7
    per frame). Real platforms vibrate; a perfectly smooth attitude makes the ground ring pattern
    unrealistically stable from frame to frame (see README, Day 2).

    Returns (N, 4, 4) world-from-vehicle poses. Small pitch/roll/z bumps make it truly 6-DoF.
    """
    rng = np.random.default_rng(seed + 1)
    half = block / 2 - corner_radius
    straight = 2 * half
    arc = 0.5 * np.pi * corner_radius
    perim = 4 * (straight + arc)
    # speed profile: smoothstep ramp from 0 to cruise speed, then constant
    k = np.arange(n_frames, dtype=float)
    if ramp_frames > 0:
        u = np.clip(k / ramp_frames, 0, 1)
        speed = u * u * (3 - 2 * u)
    else:
        speed = np.ones(n_frames)
    speed[0] = 0.0
    dist = np.cumsum(speed)
    s_all = dist / dist[-1] * laps * perim * (n_frames - 1) / n_frames

    def point(s):
        s = s % perim
        seg = straight + arc
        k, u = int(s // seg), s % seg
        # start at bottom edge going +x
        if u < straight:
            p = np.array([-half + u, -block / 2])
            yaw = 0.0
        else:
            a = (u - straight) / corner_radius
            c = np.array([half, -half])
            p = c + corner_radius * np.array([np.sin(a), -np.cos(a)])
            yaw = a
        R = np.array([[np.cos(k * np.pi / 2), -np.sin(k * np.pi / 2)],
                      [np.sin(k * np.pi / 2), np.cos(k * np.pi / 2)]])
        return R @ p, yaw + k * np.pi / 2

    # Continuous-curvature path: sample the rounded square densely, then low-pass filter it
    # (circular Gaussian, sigma ~6 m). Real vehicles steer in gradually; a straight-to-arc
    # junction would make the yaw rate jump from 0 to ~6 deg/frame in a single frame.
    ds = 0.25
    s_dense = np.arange(0, perim, ds)
    xy_dense = np.array([point(si)[0] for si in s_dense])
    sig = 6.0 / ds
    kx = np.arange(-int(4 * sig), int(4 * sig) + 1)
    kern = np.exp(-0.5 * (kx / sig) ** 2)
    kern /= kern.sum()
    pad = len(kx) // 2
    xy_pad = np.concatenate([xy_dense[-pad:], xy_dense, xy_dense[:pad]])
    xy_s = np.stack([np.convolve(xy_pad[:, d], kern, mode="valid") for d in range(2)], 1)
    tang = np.roll(xy_s, -1, 0) - np.roll(xy_s, 1, 0)
    yaw_dense = np.unwrap(np.arctan2(tang[:, 1], tang[:, 0]))
    yaw_dense = np.concatenate([yaw_dense, yaw_dense[:1] + 2 * np.pi])
    xy_s = np.concatenate([xy_s, xy_s[:1]])
    s_ext = np.append(s_dense, perim)

    poses = np.empty((n_frames, 4, 4))
    bump_phase = rng.uniform(0, 2 * np.pi, 3)
    a = 0.7
    jit = np.zeros((n_frames, 2))
    for i in range(1, n_frames):
        jit[i] = a * jit[i - 1] + np.sqrt(1 - a * a) * rng.normal(0, np.deg2rad(jitter_deg), 2)
    for i, s in enumerate(s_all):
        lap, sm = divmod(s, perim)
        x = np.interp(sm, s_ext, xy_s[:, 0])
        y = np.interp(sm, s_ext, xy_s[:, 1])
        yaw = np.interp(sm, s_ext, yaw_dense) + 2 * np.pi * lap
        z = 0.05 * np.sin(s / 7.0 + bump_phase[0])
        pitch = np.deg2rad(0.6) * np.sin(s / 11.0 + bump_phase[1]) + jit[i, 0]
        roll = np.deg2rad(0.4) * np.sin(s / 9.0 + bump_phase[2]) + jit[i, 1]
        poses[i] = se3(yaw_matrix(yaw, pitch, roll), np.array([x, y, z]))
    return poses


def _beam_directions(cfg: LidarConfig) -> np.ndarray:
    elev = np.deg2rad(np.linspace(cfg.fov_down_deg, cfg.fov_up_deg, cfg.n_beams))
    azim = np.linspace(-np.pi, np.pi, cfg.n_azimuth, endpoint=False)
    E, A = np.meshgrid(elev, azim, indexing="ij")
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1)
    return d.reshape(-1, 3)


def raycast(world: World, origin: np.ndarray, dirs: np.ndarray, max_range: float) -> np.ndarray:
    """Return range along each unit ray (inf where nothing is hit)."""
    t_best = np.full(len(dirs), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / dirs

        # Ground plane z = 0
        t = -origin[2] * inv[:, 2]
        t_best = np.where((t > 0) & (t < t_best), t, t_best)

        # Axis-aligned boxes (slab test)
        for b0, b1 in zip(world.box_min, world.box_max):
            t1 = (b0 - origin) * inv
            t2 = (b1 - origin) * inv
            tmin = np.nanmax(np.minimum(t1, t2), axis=1)
            tmax = np.nanmin(np.maximum(t1, t2), axis=1)
            hit = (tmax >= tmin) & (tmin > 0) & (tmin < t_best)
            t_best = np.where(hit, tmin, t_best)

        # Vertical cylinders
        dx, dy = dirs[:, 0], dirs[:, 1]
        a = dx * dx + dy * dy
        for (cx, cy), r, h in zip(world.cyl_xy, world.cyl_r, world.cyl_h):
            ox, oy = origin[0] - cx, origin[1] - cy
            b = 2 * (ox * dx + oy * dy)
            c = ox * ox + oy * oy - r * r
            disc = b * b - 4 * a * c
            t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
            z = origin[2] + t * dirs[:, 2]
            hit = (disc >= 0) & (t > 0) & (t < t_best) & (z >= 0) & (z <= h)
            t_best = np.where(hit, t, t_best)

    t_best[t_best > max_range] = np.inf
    return t_best


@dataclass
class Simulator:
    world: World = field(default_factory=make_city)
    cfg: LidarConfig = field(default_factory=LidarConfig)
    seed: int = 0

    def __post_init__(self):
        self._dirs = _beam_directions(self.cfg)
        self._rng = np.random.default_rng(self.seed)

    def scan(self, T_world_sensor: np.ndarray) -> np.ndarray:
        """Simulate one (instantaneous, i.e. not yet skewed) scan. Returns (N, 3) in sensor frame.

        Takes the pose of the *sensor* (see `sensor_poses`), which is what odometry estimates.
        """
        R, origin = T_world_sensor[:3, :3], T_world_sensor[:3, 3]
        dirs_w = self._dirs @ R.T
        rng_ = raycast(self.world, origin, dirs_w, self.cfg.max_range)
        keep = np.isfinite(rng_) & (rng_ > self.cfg.min_range)
        keep &= self._rng.random(len(rng_)) > self.cfg.dropout
        r = rng_[keep] + self._rng.normal(0, self.cfg.range_noise, keep.sum())
        return self._dirs[keep] * r[:, None]

    def sensor_poses(self, vehicle_poses: np.ndarray) -> np.ndarray:
        """Ground-truth poses of the LiDAR itself (what odometry estimates)."""
        out = vehicle_poses.copy()
        out[:, :3, 3] += out[:, :3, :3] @ np.array([0.0, 0.0, self.cfg.mount_height])
        return out
