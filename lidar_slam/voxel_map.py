"""Voxel-hash local map (KISS-ICP, Vizzo et al., RA-L 2023, Sec. III-C).

The map stores raw points in world coordinates, bucketed by integer voxel index:
  * at most `max_points_per_voxel` points per voxel, which bounds density without
    resampling (KISS-ICP keeps real measurements instead of voxel centroids). Older points win,
    so the map stays stable once a voxel is full.
  * points farther than `max_distance` from the current pose are evicted, so memory
    and query time stay bounded on arbitrarily long runs.

Unlike a scan-to-scan target, this map is built from many scans taken at different poses.
That breaks up the sensor-fixed beam pattern behind Day 1's "ring bias".

Implementation: fully vectorised. Voxel indices are packed into a single int64 key
(21 bits per axis), and the per-voxel cap is enforced with a stable sort + rank-in-group.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

_OFF = 1 << 20  # supports |voxel index| < 2^20 per axis (1M voxels: ~1000 km at 1 m voxels)


def voxel_keys(pts: np.ndarray, voxel_size: float) -> np.ndarray:
    ijk = np.floor(pts / voxel_size).astype(np.int64) + _OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


@dataclass
class VoxelHashMap:
    voxel_size: float = 1.0
    max_distance: float = 100.0
    max_points_per_voxel: int = 20

    def __post_init__(self):
        self._pts = np.empty((0, 3))
        self._keys = np.empty(0, np.int64)
        self._tree: cKDTree | None = None

    def add_points(self, pts_world: np.ndarray) -> None:
        pts = np.concatenate([self._pts, pts_world])
        keys = np.concatenate([self._keys, voxel_keys(pts_world, self.voxel_size)])
        order = np.argsort(keys, kind="stable")  # stable => existing points keep priority
        k_sorted = keys[order]
        starts = np.flatnonzero(np.r_[True, k_sorted[1:] != k_sorted[:-1]])
        group_start = np.repeat(starts, np.diff(np.r_[starts, len(k_sorted)]))
        rank = np.arange(len(k_sorted)) - group_start
        keep = order[rank < self.max_points_per_voxel]
        keep.sort()
        self._pts, self._keys = pts[keep], keys[keep]
        self._tree = None

    def remove_far(self, origin: np.ndarray) -> None:
        near = np.sum((self._pts - origin) ** 2, axis=1) <= self.max_distance ** 2
        if not near.all():
            self._pts, self._keys = self._pts[near], self._keys[near]
            self._tree = None

    def update(self, pts_world: np.ndarray, origin: np.ndarray) -> None:
        self.add_points(pts_world)
        self.remove_far(origin)

    @property
    def points(self) -> np.ndarray:
        return self._pts

    @property
    def tree(self) -> cKDTree:
        if self._tree is None:
            self._tree = cKDTree(self._pts if len(self._pts) else np.zeros((1, 3)))
        return self._tree

    def empty(self) -> bool:
        return len(self._pts) == 0

    def __len__(self) -> int:
        return len(self._pts)
