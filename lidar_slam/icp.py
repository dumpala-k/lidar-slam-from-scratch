"""Day 1 baseline: point-to-point ICP (Besl & McKay, 1992) with a KD-tree and a fixed rejection gate.

This is deliberately the "textbook" version. Its weaknesses (a hand-tuned correspondence
threshold, no robust kernel, sensitivity to motion) are exactly what Days 2-3 fix.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .geometry import kabsch, rotation_angle, transform


@dataclass
class ICPResult:
    T: np.ndarray
    iterations: int
    inlier_ratio: float
    rmse: float
    converged: bool


def icp_point_to_point(src: np.ndarray, tgt: np.ndarray | cKDTree, T0: np.ndarray | None = None,
                       max_corr_dist: float = 1.0, max_iter: int = 50,
                       tol_t: float = 1e-4, tol_r: float = 1e-5) -> ICPResult:
    """Find T such that T * src ~= tgt."""
    tree = tgt if isinstance(tgt, cKDTree) else cKDTree(tgt)
    tgt_pts = tree.data
    T = np.eye(4) if T0 is None else T0.copy()
    converged, it, mask, d = False, 0, np.zeros(len(src), bool), np.zeros(len(src))
    for it in range(1, max_iter + 1):
        moved = transform(T, src)
        d, j = tree.query(moved, distance_upper_bound=max_corr_dist)
        mask = np.isfinite(d)
        if mask.sum() < 10:
            break
        dT = kabsch(moved[mask], tgt_pts[j[mask]])
        T = dT @ T
        if np.linalg.norm(dT[:3, 3]) < tol_t and rotation_angle(dT[:3, :3]) < tol_r:
            converged = True
            break
    rmse = float(np.sqrt(np.mean(d[mask] ** 2))) if mask.any() else np.inf
    return ICPResult(T, it, float(mask.mean()), rmse, converged)
