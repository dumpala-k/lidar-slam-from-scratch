"""KISS-ICP odometry, implemented from the paper:

    I. Vizzo, T. Guadagnino, B. Mersch, L. Wiesmann, J. Behley, C. Stachniss,
    "KISS-ICP: In Defense of Point-to-Point ICP - Simple, Accurate, and Robust Registration
    If Done the Right Way", IEEE RA-L 2023.

The pipeline for each scan (deskewing is added on Day 3):
  1. Constant-velocity prediction  T_pred = T_{k-1} @ (T_{k-2}^-1 @ T_{k-1})
  2. Double voxel downsampling: alpha*v for the map update, beta*v for registration (alpha=0.5, beta=1.5)
  3. Adaptive correspondence threshold tau_k = 3 * sigma_k, where sigma_k comes from how far the
     motion model's predictions have been off so far (Sec. III-D, Eq. 4-6)
  4. Point-to-point ICP against the voxel-hash local map, solved by Gauss-Newton on SE(3)
     with a Geman-McClure robust kernel of scale sigma_k / 3 (Sec. III-E)
  5. Map update with the alpha-downsampled scan, eviction of far voxels
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import inv, orthonormalize, rotation_angle, se3, transform, voxel_downsample
from .voxel_map import VoxelHashMap


# ---------------------------------------------------------------------------- SE(3) utils
def skew(v: np.ndarray) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def so3_exp(w: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(w)
    K = skew(w)
    if th < 1e-10:
        return np.eye(3) + K
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """xi = (rho, phi). Uses a decoupled update (rotation about the transformed point cloud origin),
    which is what point-to-point Gauss-Newton with J = [I, -[p]x] linearises."""
    return se3(so3_exp(xi[3:]), xi[:3])


# ---------------------------------------------------------------------------- adaptive threshold
@dataclass
class AdaptiveThreshold:
    """Sec. III-D. The model deviation between the prediction and the ICP result, written as a
    point displacement at max range:  delta = 2 * r_max * sin(theta/2) + ||t||.
    Corrections are only collected when the vehicle actually moves more than `min_motion`."""
    initial_threshold: float = 2.0
    min_motion: float = 0.1
    max_range: float = 80.0

    def __post_init__(self):
        self._sse = 0.0
        self._n = 0

    def value(self) -> float:
        if self._n == 0:
            return self.initial_threshold
        return 3.0 * np.sqrt(self._sse / self._n)

    def update(self, correction: np.ndarray, motion: np.ndarray) -> None:
        if np.linalg.norm(motion[:3, 3]) < self.min_motion:
            return
        theta = rotation_angle(correction[:3, :3])
        delta = 2.0 * self.max_range * np.sin(theta / 2.0) + np.linalg.norm(correction[:3, 3])
        self._sse += delta ** 2
        self._n += 1


# ---------------------------------------------------------------------------- registration
def register_to_map(src: np.ndarray, vmap: VoxelHashMap, T0: np.ndarray, max_corr: float,
                    kernel_scale: float, max_iter: int = 500, eps: float = 1e-4) -> tuple[np.ndarray, int]:
    """Robust point-to-point ICP: argmin_T sum rho(||T p_i - q_i||), Geman-McClure rho.

    Gauss-Newton with left perturbation: r_i = p'_i - q_i,  J_i = [I, -[p'_i]x],
    w_i = s^2 / (s + r_i^2)^2  (IRLS weights of rho(r) = (r^2/2) / (s + r^2)).
    """
    tree, tgt = vmap.tree, vmap.points
    T = T0.copy()
    s = kernel_scale
    it = 0
    for it in range(1, max_iter + 1):
        p = transform(T, src)
        d, j = tree.query(p, distance_upper_bound=max_corr)
        m = np.isfinite(d)
        if m.sum() < 6:
            break
        # Linearise about the current sensor position c, not the world origin: world points are
        # tens to hundreds of metres from the origin, which ill-conditions the rotation block.
        c = T[:3, 3].copy()
        p, q = p[m] - c, tgt[j[m]] - c
        r = p - q
        w = s ** 2 / (s + np.sum(r * r, axis=1)) ** 2
        # Build J^T W J and J^T W r in closed form (no per-point 3x6 matrices)
        sw = w.sum()
        wp = p * w[:, None]
        Sp = wp.sum(0)
        P = (p.T * w) @ p  # sum w p p^T
        H = np.zeros((6, 6))
        H[:3, :3] = sw * np.eye(3)
        H[:3, 3:] = -skew(Sp)
        H[3:, :3] = skew(Sp)
        H[3:, 3:] = np.trace(P) * np.eye(3) - P  # sum w [p]x^T [p]x
        g = np.zeros(6)
        g[:3] = (r * w[:, None]).sum(0)
        g[3:] = np.cross(wp, r).sum(0)  # J_rot = -[p]x  =>  J_rot^T r = [p]x r = p x r
        dx = -np.linalg.solve(H, g)
        C = se3(np.eye(3), c)
        T = C @ se3_exp(dx) @ inv(C) @ T
        if np.linalg.norm(dx) < eps:
            break
    return T, it


# ---------------------------------------------------------------------------- pipeline
@dataclass
class KissConfig:
    max_range: float = 80.0
    min_range: float = 2.0
    voxel_size: float | None = None  # default: max_range / 100 (paper)
    max_points_per_voxel: int = 20
    initial_threshold: float = 2.0
    min_motion: float = 0.1
    alpha: float = 0.5
    beta: float = 1.5
    max_iter: int = 500
    use_adaptive_threshold: bool = True
    use_robust_kernel: bool = True
    fixed_threshold: float = 1.0  # used only when the adaptive threshold is disabled (ablation)

    def __post_init__(self):
        if self.voxel_size is None:
            self.voxel_size = self.max_range / 100.0


@dataclass
class KissICP:
    cfg: KissConfig = field(default_factory=KissConfig)

    def __post_init__(self):
        c = self.cfg
        self.map = VoxelHashMap(c.voxel_size, c.max_range, c.max_points_per_voxel)
        self.thr = AdaptiveThreshold(c.initial_threshold, c.min_motion, c.max_range)
        self.poses: list[np.ndarray] = []
        self.stats: list[dict] = []

    def _predict(self) -> tuple[np.ndarray, np.ndarray]:
        if len(self.poses) < 2:
            delta = np.eye(4)
        else:
            delta = inv(self.poses[-2]) @ self.poses[-1]
        last = self.poses[-1] if self.poses else np.eye(4)
        return last @ delta, delta

    def register(self, scan: np.ndarray) -> np.ndarray:
        c = self.cfg
        rng = np.linalg.norm(scan, axis=1)
        scan = scan[(rng > c.min_range) & (rng < c.max_range)]
        frame = voxel_downsample(scan, c.alpha * c.voxel_size)
        source = voxel_downsample(frame, c.beta * c.voxel_size)

        T_pred, _ = self._predict()
        if self.map.empty():
            T = T_pred
            iters = 0
            tau = self.thr.value()
        else:
            tau = self.thr.value() if c.use_adaptive_threshold else c.fixed_threshold
            # Without the robust kernel, a huge scale makes all weights ~1/s^2 (plain least squares)
            s = tau / 3.0 if c.use_robust_kernel else 1e6
            T, iters = register_to_map(source, self.map, T_pred, tau, s, c.max_iter)

        T = orthonormalize(T)
        correction = inv(T_pred) @ T  # how wrong the motion model was
        motion = inv(self.poses[-1]) @ T if self.poses else np.eye(4)
        self.thr.update(correction, motion)
        self.poses.append(T)
        self.map.update(transform(T, frame), T[:3, 3])
        self.stats.append(dict(iterations=iters, threshold=tau, map_points=len(self.map)))
        return T
