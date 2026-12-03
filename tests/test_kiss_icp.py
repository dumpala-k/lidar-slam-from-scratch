import numpy as np
import pytest

from lidar_slam.geometry import inv, orthonormalize, rotation_angle, se3, transform, voxel_downsample, yaw_matrix
from lidar_slam.icp import icp_point_to_point
from lidar_slam.kiss_icp import AdaptiveThreshold, KissICP, register_to_map, se3_exp, so3_exp
from lidar_slam.metrics import kitti_drift, relative_to_first
from lidar_slam.sim import Simulator, loop_trajectory
from lidar_slam.voxel_map import VoxelHashMap


# ------------------------------------------------------------------ voxel map
def test_voxel_map_caps_points_per_voxel_and_keeps_oldest():
    m = VoxelHashMap(voxel_size=1.0, max_distance=1e3, max_points_per_voxel=5)
    first = np.full((5, 3), 0.5) + np.arange(5)[:, None] * 0.01
    m.update(first, np.zeros(3))
    m.update(np.full((10, 3), 0.7), np.zeros(3))  # same voxel, should be rejected
    assert len(m) == 5 and np.allclose(np.sort(m.points[:, 0]), first[:, 0])


def test_voxel_map_evicts_far_points():
    m = VoxelHashMap(voxel_size=1.0, max_distance=10.0)
    m.update(np.array([[0.0, 0, 0], [5, 0, 0], [50, 0, 0]]), origin=np.zeros(3))
    assert len(m) == 2
    m.update(np.empty((0, 3)), origin=np.array([14.0, 0, 0]))
    assert len(m) == 1 and np.allclose(m.points[0], [5, 0, 0])


def test_voxel_map_handles_negative_coordinates():
    m = VoxelHashMap(voxel_size=1.0, max_distance=1e4, max_points_per_voxel=1)
    m.update(np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], [-0.4, -0.4, -0.4]]), np.zeros(3))
    assert len(m) == 2  # -0.5 and -0.4 share voxel (-1,-1,-1); +0.5 is in (0,0,0)


# ------------------------------------------------------------------ SE(3) / numerics
def test_so3_exp_is_a_rotation():
    rng = np.random.default_rng(0)
    for s in (1e-9, 1e-4, 0.3, 2.0):
        R = so3_exp(rng.normal(size=3) * s)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1)


def test_orthonormalize_stops_constant_velocity_roundoff_blowup():
    """Regression test for the Day 2 bug: recursive constant-velocity composition amplifies round-off."""
    T_prev, T = np.eye(4), se3(yaw_matrix(0.01, 0.002, -0.001), np.array([1.0, 0.0, 0.0]))
    T[:3, :3] += 1e-12  # a tiny bit of round-off
    for _ in range(80):
        T_prev, T = T, orthonormalize(T @ (inv(T_prev) @ T))
    R = T[:3, :3]
    assert np.abs(R.T @ R - np.eye(3)).max() < 1e-12


# ------------------------------------------------------------------ registration
def test_gauss_newton_exact_far_from_origin():
    rng = np.random.default_rng(1)
    P = rng.uniform(-20, 20, (3000, 3)) + np.array([300.0, -200.0, 5.0])  # far from the world origin
    m = VoxelHashMap(0.5, 1e4, 1000)
    m.update(P, P.mean(0))
    T_true = se3(yaw_matrix(0.04, -0.01, 0.02), np.array([0.5, -0.3, 0.1]))
    src = transform(inv(T_true), P)
    T, _ = register_to_map(src, m, np.eye(4), max_corr=3.0, kernel_scale=10.0)
    assert np.abs(T - T_true).max() < 1e-8


def test_robust_kernel_rejects_outliers():
    rng = np.random.default_rng(2)
    P = rng.uniform(-15, 15, (3000, 3))
    m = VoxelHashMap(0.5, 1e4, 1000)
    m.update(P, np.zeros(3))
    T_true = se3(yaw_matrix(0.02), np.array([0.3, 0.1, 0.0]))
    src = transform(inv(T_true), P)
    src[:600] += rng.normal(0, 0.6, (600, 3))  # 20 % gross outliers inside the gate
    T_rob, _ = register_to_map(src, m, np.eye(4), max_corr=2.0, kernel_scale=0.05)
    T_ls, _ = register_to_map(src, m, np.eye(4), max_corr=2.0, kernel_scale=1e6)
    err = lambda T: np.linalg.norm((inv(T_true) @ T)[:3, 3])  # noqa: E731
    assert err(T_rob) < 0.02 and err(T_rob) < 0.5 * err(T_ls)


def test_adaptive_threshold_tracks_model_error_and_ignores_standstill():
    thr = AdaptiveThreshold(initial_threshold=2.0, min_motion=0.1, max_range=80.0)
    assert thr.value() == 2.0
    still = se3(np.eye(3), np.array([0.01, 0, 0]))
    thr.update(se3(np.eye(3), np.array([5.0, 0, 0])), still)  # vehicle not moving: ignored
    assert thr.value() == 2.0
    moving = se3(np.eye(3), np.array([1.0, 0, 0]))
    for _ in range(10):
        thr.update(se3(np.eye(3), np.array([0.1, 0, 0])), moving)
    assert np.isclose(thr.value(), 0.3)  # 3 * sigma, sigma = 0.1 m


# ------------------------------------------------------------------ end to end
def test_scan_to_map_beats_scan_to_scan_on_the_same_pair():
    """The core Day 2 claim, isolated: same scans, same prediction, map instead of last scan."""
    sim = Simulator(seed=0)
    gt = sim.sensor_poses(loop_trajectory(400, seed=0))
    k = KissICP()
    for i in range(60):
        k.register(sim.scan(gt[i]))
    rel = relative_to_first(gt)
    off = k.poses[-1] @ inv(rel[59])
    T_target = off @ rel[60]
    T_cv = k.poses[-1] @ (inv(k.poses[-2]) @ k.poses[-1])
    scan = sim.scan(gt[60])
    src = voxel_downsample(voxel_downsample(scan, 0.4), 1.2)
    T_map, _ = register_to_map(src, k.map, T_cv, 1.0, 1.0 / 3)
    prev = transform(k.poses[-1], voxel_downsample(sim.scan(gt[59]), 0.5))
    T_s2s = icp_point_to_point(src, prev, T_cv, max_corr_dist=1.0).T
    e = lambda T: np.linalg.norm((inv(T_target) @ T)[:3, 3])  # noqa: E731
    assert e(T_map) < 0.05 and e(T_map) < e(T_s2s)


@pytest.mark.slow
def test_kiss_icp_low_drift_on_first_150_frames():
    sim = Simulator(seed=1)
    gt = sim.sensor_poses(loop_trajectory(400, seed=1))[:150]
    k = KissICP()
    for T in gt:
        k.register(sim.scan(T))
    est = np.stack(k.poses)
    t_pct, r = kitti_drift(gt, est, lengths=(50, 100))
    assert t_pct < 0.6, t_pct
    assert np.rad2deg(rotation_angle((inv(relative_to_first(gt)[-1]) @ est[-1])[:3, :3])) < 1.0
