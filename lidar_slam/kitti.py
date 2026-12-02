"""KITTI odometry format I/O (used for real-data benchmarking from Day 4).

Velodyne scans:  sequences/XX/velodyne/NNNNNN.bin  -> float32 (x, y, z, reflectance)
Poses:           poses/XX.txt  -> 12 floats per line (row-major 3x4, camera frame)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def load_velodyne(path: str | Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)[:, :3].astype(np.float64)


def load_poses(path: str | Path) -> np.ndarray:
    raw = np.loadtxt(path).reshape(-1, 3, 4)
    poses = np.tile(np.eye(4), (len(raw), 1, 1))
    poses[:, :3, :] = raw
    return poses


def save_poses(path: str | Path, poses: np.ndarray) -> None:
    np.savetxt(path, poses[:, :3, :].reshape(len(poses), -1), fmt="%.9e")


def iter_sequence(root: str | Path, seq: str = "00"):
    for f in sorted((Path(root) / "sequences" / seq / "velodyne").glob("*.bin")):
        yield load_velodyne(f)
