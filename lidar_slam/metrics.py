"""Trajectory metrics used for every day's benchmark table.

* ATE  - absolute trajectory error (RMSE of positions), after aligning first poses.
* RPE  - relative pose error over a fixed frame gap (translation m, rotation deg).
* KITTI drift - average translational error (%) and rotational error (deg/100 m) over
  path segments, following the KITTI odometry devkit (Geiger et al., CVPR 2012).
"""
from __future__ import annotations

import numpy as np

from .geometry import inv, rotation_angle


def relative_to_first(poses: np.ndarray) -> np.ndarray:
    T0 = inv(poses[0])
    return np.einsum("ij,njk->nik", T0, poses)


def ate_rmse(gt: np.ndarray, est: np.ndarray) -> float:
    gt, est = relative_to_first(gt), relative_to_first(est)
    return float(np.sqrt(np.mean(np.sum((gt[:, :3, 3] - est[:, :3, 3]) ** 2, axis=1))))


def rpe(gt: np.ndarray, est: np.ndarray, delta: int = 1) -> tuple[float, float]:
    et, er = [], []
    for i in range(len(gt) - delta):
        dg = inv(gt[i]) @ gt[i + delta]
        de = inv(est[i]) @ est[i + delta]
        E = inv(dg) @ de
        et.append(np.linalg.norm(E[:3, 3]))
        er.append(np.rad2deg(rotation_angle(E[:3, :3])))
    return float(np.sqrt(np.mean(np.square(et)))), float(np.sqrt(np.mean(np.square(er))))


def kitti_drift(gt: np.ndarray, est: np.ndarray,
                lengths=(100, 200, 300, 400, 500, 600, 700, 800), step: int = 10) -> tuple[float, float]:
    """Returns (translational error %, rotational error deg/100m). Uses lengths that fit the sequence."""
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1))])
    t_err, r_err = [], []
    for first in range(0, len(gt), step):
        for L in lengths:
            last = np.searchsorted(d, d[first] + L)
            if last >= len(gt):
                continue
            dg = inv(gt[first]) @ gt[last]
            de = inv(est[first]) @ est[last]
            E = inv(de) @ dg
            t_err.append(np.linalg.norm(E[:3, 3]) / L)
            r_err.append(rotation_angle(E[:3, :3]) / L)
    if not t_err:
        return float("nan"), float("nan")
    return 100 * float(np.mean(t_err)), float(np.rad2deg(np.mean(r_err)) * 100)


def summary(gt: np.ndarray, est: np.ndarray) -> dict:
    t1, r1 = rpe(gt, est, 1)
    td, rd = kitti_drift(gt, est, lengths=(50, 100, 200, 300))
    return {"ATE_m": ate_rmse(gt, est), "RPE_t_m": t1, "RPE_r_deg": r1,
            "drift_t_pct": td, "drift_r_deg_per_100m": rd}
