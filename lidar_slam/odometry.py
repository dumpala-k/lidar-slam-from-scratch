"""Scan-to-scan LiDAR odometry (Day 1 baseline).

pose_k = pose_{k-1} @ T_{k-1,k},   T_{k-1,k} = ICP(scan_k -> scan_{k-1}),
initialised with a constant-velocity prediction.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import voxel_downsample
from .icp import icp_point_to_point


@dataclass
class OdometryConfig:
    voxel_size: float = 0.5
    max_corr_dist: float = 1.0
    max_iter: int = 50
    constant_velocity: bool = True
    # Crude ground removal (sensor-frame z cut). Exposes the "ring bias" of naive ICP; Day 2 replaces it.
    ground_z: float | None = None


@dataclass
class ScanToScanOdometry:
    cfg: OdometryConfig = field(default_factory=OdometryConfig)

    def __post_init__(self):
        self.poses: list[np.ndarray] = []
        self.stats: list[dict] = []
        self._prev: np.ndarray | None = None
        self._last_delta = np.eye(4)

    def register(self, scan: np.ndarray) -> np.ndarray:
        if self.cfg.ground_z is not None:
            scan = scan[scan[:, 2] > self.cfg.ground_z]
        frame = voxel_downsample(scan, self.cfg.voxel_size)
        if self._prev is None:
            self.poses.append(np.eye(4))
        else:
            T0 = self._last_delta if self.cfg.constant_velocity else np.eye(4)
            res = icp_point_to_point(frame, self._prev, T0, self.cfg.max_corr_dist, self.cfg.max_iter)
            self._last_delta = res.T
            self.poses.append(self.poses[-1] @ res.T)
            self.stats.append(dict(iterations=res.iterations, inliers=res.inlier_ratio, rmse=res.rmse))
        self._prev = frame
        return self.poses[-1]
