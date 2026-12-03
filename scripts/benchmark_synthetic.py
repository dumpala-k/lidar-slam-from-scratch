"""Run odometry on the synthetic city loop and print/plot the benchmark.

    python scripts/benchmark_synthetic.py --frames 400 --out docs/day1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lidar_slam.geometry import transform  # noqa: E402
from lidar_slam.metrics import relative_to_first, summary  # noqa: E402
from lidar_slam.kiss_icp import KissConfig, KissICP  # noqa: E402
from lidar_slam.odometry import OdometryConfig, ScanToScanOdometry  # noqa: E402
from lidar_slam.sim import Simulator, loop_trajectory  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=400)
    ap.add_argument("--out", type=Path, default=Path("docs/day1"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ground-z", type=float, default=None, help="drop points below this sensor-frame z")
    ap.add_argument("--method", choices=["scan2scan", "kiss"], default="scan2scan")
    ap.add_argument("--no-adaptive", action="store_true", help="KISS ablation: fixed 1 m threshold")
    ap.add_argument("--no-kernel", action="store_true", help="KISS ablation: plain least squares")
    ap.add_argument("--ramp", type=int, default=30, help="frames to accelerate from rest (0 = start at speed)")
    ap.add_argument("--jitter", type=float, default=0.1, help="suspension pitch/roll jitter std [deg]")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    sim = Simulator(seed=args.seed)
    gt = sim.sensor_poses(loop_trajectory(args.frames, seed=args.seed, ramp_frames=args.ramp, jitter_deg=args.jitter))
    if args.method == "kiss":
        odo = KissICP(KissConfig(use_adaptive_threshold=not args.no_adaptive,
                                 use_robust_kernel=not args.no_kernel))
    else:
        odo = ScanToScanOdometry(OdometryConfig(ground_z=args.ground_z))

    t0, map_pts = time.perf_counter(), []
    for k, T in enumerate(gt):
        scan = sim.scan(T)
        if args.ground_z is not None and args.method == "kiss":
            scan = scan[scan[:, 2] > args.ground_z]
        pose = odo.register(scan)
        if k % 10 == 0:
            map_pts.append(transform(pose, scan[::40]))
        if k % 50 == 0:
            print(f"frame {k:4d}/{len(gt)}  pts={len(scan)}", flush=True)
        if not np.isfinite(pose).all():
            raise SystemExit(f"diverged at frame {k}")
    dt = time.perf_counter() - t0

    est = np.stack(odo.poses)
    res = summary(gt, est)
    res["fps"] = len(gt) / dt
    res["mean_icp_iters"] = float(np.mean([s["iterations"] for s in odo.stats]))
    res["config"] = vars(args) | {"out": str(args.out)}
    print(json.dumps(res, indent=2))

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics.json").write_text(json.dumps(res, indent=2))
    np.save(args.out / "est_poses.npy", est)

    if args.no_plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    g, e = relative_to_first(gt)[:, :3, 3], est[:, :3, 3]
    m = np.concatenate(map_pts)
    m = m[(m[:, 2] > 0.5)]  # drop ground for a readable top-down map (est frame = first sensor pose)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    ax[0].scatter(m[:, 0], m[:, 1], s=0.2, c="0.7", rasterized=True)
    ax[0].plot(g[:, 0], g[:, 1], "k-", lw=2, label="ground truth")
    ax[0].plot(e[:, 0], e[:, 1], "-", c="#d62728", lw=1.5, label="estimate")
    ax[0].set_aspect("equal"); ax[0].legend(); ax[0].set_title("Trajectory + map built from the estimate")
    err = np.linalg.norm(g - e, axis=1)
    ax[1].plot(err, c="#d62728"); ax[1].set_xlabel("frame"); ax[1].set_ylabel("position error [m]")
    ax[1].set_title(f"ATE {res['ATE_m']:.2f} m | drift {res['drift_t_pct']:.2f} %")
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out / "trajectory.png", dpi=130)
    print("saved", args.out / "trajectory.png")


if __name__ == "__main__":
    main()
