import numpy as np
import pytest

from lidar_slam.geometry import inv, kabsch, rotation_angle, se3, transform, voxel_downsample, yaw_matrix
from lidar_slam.icp import icp_point_to_point
from lidar_slam.metrics import ate_rmse, kitti_drift, rpe
from lidar_slam.sim import Simulator, loop_trajectory


def random_T(rng, max_t=1.0, max_deg=5.0):
    a = np.deg2rad(max_deg)
    return se3(yaw_matrix(*rng.uniform(-a, a, 3)), rng.uniform(-max_t, max_t, 3))


def test_kabsch_exact():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(500, 3))
    T = random_T(rng, 5, 40)
    est = kabsch(P, transform(T, P))
    assert np.allclose(est, T, atol=1e-9)


def test_inverse_roundtrip():
    T = random_T(np.random.default_rng(1))
    assert np.allclose(T @ inv(T), np.eye(4))


def test_voxel_downsample_one_per_voxel():
    P = np.random.default_rng(2).uniform(0, 10, (20000, 3))
    D = voxel_downsample(P, 1.0)
    assert len(D) <= 1000 and len(np.unique(np.floor(D), axis=0)) == len(D)


def test_simulator_trajectory_is_closed_loop():
    poses = loop_trajectory(400)
    steps = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
    assert steps[0] < 0.01  # starts from rest
    cruise = steps[40:]
    assert cruise.std() < 0.05 * cruise.mean()  # then constant speed
    # laps=1.15 => some late frame comes back within a few metres of the start
    d0 = np.linalg.norm(poses[300:, :3, 3] - poses[0, :3, 3], axis=1)
    assert d0.min() < 2.0


def test_icp_exact_on_unpatterned_cloud():
    rng = np.random.default_rng(3)
    P = rng.uniform(-20, 20, (4000, 3))
    T = random_T(rng, 0.5, 3)
    res = icp_point_to_point(P, transform(T, P), np.eye(4), max_corr_dist=2.0)
    assert res.converged and np.allclose(res.T, T, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_icp_recovers_motion_between_real_scans(seed):
    # Known Day-1 limitation: scan-to-scan point-to-point ICP on sensor-fixed beam patterns is
    # biased along the direction of travel (up to ~15 cm/frame). Day 2's scan-to-map fixes it
    # (see tests/test_kiss_icp.py).
    sim = Simulator(seed=seed)
    gt = sim.sensor_poses(loop_trajectory(400, seed=seed))
    i = 37
    # Ground removed: with ground, sensor-fixed scan rings bias naive ICP toward zero motion (see README).
    a, b = (voxel_downsample(s[s[:, 2] > -1.5], 0.5) for s in (sim.scan(gt[i]), sim.scan(gt[i + 1])))
    T_true = inv(gt[i]) @ gt[i + 1]
    T_cv = inv(gt[i - 1]) @ gt[i]  # constant-velocity prediction, as the odometry uses
    res = icp_point_to_point(b, a, T_cv, max_corr_dist=1.0)
    E = inv(T_true) @ res.T
    assert np.linalg.norm(E[:3, 3]) < 0.15
    assert np.rad2deg(rotation_angle(E[:3, :3])) < 0.3


def test_metrics_zero_for_perfect_estimate_and_scale_with_bias():
    gt = loop_trajectory(200)
    assert ate_rmse(gt, gt) < 1e-9
    assert rpe(gt, gt)[0] < 1e-9
    # 1 % scale error on every step => ~1 % translational drift
    est = gt.copy()
    est[:, :3, 3] = gt[:, :3, 3] * 1.01
    t_pct, _ = kitti_drift(gt, est, lengths=(50, 100))
    assert 0.7 < t_pct < 1.3
