# LiDAR SLAM from Scratch — 7 days, 7 papers

> Building a complete LiDAR SLAM system from first principles, one research paper per day,
> with **every improvement measured** against ground truth, including what fails and why.

Robots, AVs and drones need to know where they are without GPS. LiDAR odometry + loop closure
is the backbone of most deployed systems. This repo builds one from an empty file, with nothing
but `numpy` + `scipy`, so every line is readable.

<p align="center"><img src="docs/day2/kiss_icp/seed0/trajectory.png" width="95%"><br>
<em>Day 2: KISS-ICP on the synthetic city loop (seed 0). The map is built from the estimated poses.</em></p>

## Results so far

Synthetic city loop: a 64-beam LiDAR at 10 Hz, 400 scans, 527 m, accelerating from rest to
~13 m/s, with ground truth known exactly. **Mean ± std over 4 random cities** (seeds 0-3),
reproduced by `./scripts/run_all_benchmarks.sh`.

| Day | Method | ATE [m] ↓ | Drift [%] ↓ | Rot. drift [°/100 m] ↓ |
|----:|--------|---------:|-----------:|-----------------------:|
| 1 | Point-to-point ICP, scan-to-scan | 17.17 ± 7.51 | 5.82 ± 1.90 | 4.08 ± 1.72 |
| 1 | + crude ground removal | 6.63 ± 0.30 | 2.66 ± 0.10 | 2.05 ± 0.12 |
| **2** | **KISS-ICP** (voxel-hash local map, adaptive threshold, robust kernel) | **2.05 ± 1.13** | **0.29 ± 0.10** | **0.15 ± 0.02** |
| 3 | Motion compensation (deskewing) on skewed scans | – | – | – |
| 4 | Real data: KITTI odometry benchmark | – | – | – |
| 5 | Scan Context place recognition | – | – | – |
| 6 | Pose-graph optimisation (loop closure) | – | – | – |
| 7 | Full system, ablations, demo | – | – | – |

Speed on an M3 Pro, single process, simulator included: Day 1 7.6 FPS, KISS-ICP 4.9 FPS.

### Day 2 ablations & failure cases (4 seeds each)

| Variant | ATE [m] | Drift [%] | Takeaway |
|---|---:|---:|---|
| KISS-ICP (full) | 2.05 ± 1.13 | 0.29 ± 0.10 | |
| − robust kernel (plain least squares) | 39.02 ± 10.91 | 33.72 ± 12.75 | **The kernel is what makes it work** |
| − adaptive threshold (fixed 1 m) | 2.29 ± 1.39 | 0.29 ± 0.08 | No measurable gain *in this world* (see below) |
| Starts at full speed (no ramp from rest) | 5.44 ± 4.81 | 0.38 ± 0.18 | Pays a startup offset but doesn't diverge |
| Perfectly smooth attitude (no suspension jitter) | 56.67 ± 42.15 | 9.82 ± 8.07 | **Map-smearing collapse** in some seeds |

## Roadmap — one paper per day

| Day | Problem | Paper |
|----:|---------|-------|
| 1 ✅ | Baseline odometry + a simulator with perfect ground truth | Besl & McKay, *A Method for Registration of 3-D Shapes*, TPAMI 1992 |
| 2 ✅ | Drift from scan-to-scan matching and hand-tuned thresholds | Vizzo et al., *KISS-ICP: In Defense of Point-to-Point ICP*, RA-L 2023 |
| 3 | Rolling-shutter distortion of spinning LiDARs | Constant-velocity deskewing (KISS-ICP §III-A); Dellenbach et al., *CT-ICP*, ICRA 2022 |
| 4 | Does it work on real data? | Geiger et al., *Are we ready for Autonomous Driving? KITTI*, CVPR 2012 |
| 5 | Recognising a revisited place | Kim & Kim, *Scan Context*, IROS 2018 |
| 6 | Closing the loop: global consistency | Grisetti et al., *A Tutorial on Graph-Based SLAM*, 2010 |
| 7 | Putting it together | Ablations, failure analysis, demo video |

## Day 2: what I learned

**What KISS-ICP changes** ([`lidar_slam/kiss_icp.py`](lidar_slam/kiss_icp.py), [`voxel_map.py`](lidar_slam/voxel_map.py)):
1. **Scan-to-map, not scan-to-scan.** Each scan is registered against a voxel-hash local map
   (≤ 20 raw points per 0.8 m voxel, evicted beyond 80 m) built from many past scans.
2. **Double downsampling.** The scan is downsampled at 0.5·v for the map update and at
   1.5·v for registration.
3. **Adaptive threshold.** The correspondence gate is τ = 3σ, where σ is the RMS of the
   motion model's past prediction errors, measured as point displacement at max range.
4. **Robust point-to-point ICP.** Gauss-Newton on SE(3) with a Geman-McClure kernel (scale σ/3),
   with JᵀWJ built in closed form so there are no per-point Jacobians.

**Result: 9× less drift than Day 1's best (0.29% vs 2.66%), without throwing away the ground.**

Getting there taught me more than the paper did. Four things broke along the way:

1. **Round-off blows up the motion model.** The constant-velocity prediction
   `T_{k-1}·(T_{k-2}⁻¹·T_{k-1})` multiplies the orthonormality error by about 2.4× per frame.
   After ~40 frames the "rotations" were scaling the map and the system diverged. The fix is to
   project every pose back onto SO(3) with an SVD (`geometry.orthonormalize`). A regression test
   pins this down.
2. **Linearise around the sensor, not the world origin.** World points sit hundreds of metres
   from the origin, which ill-conditions the rotation block of the Gauss-Newton system. The
   update is now applied about the current sensor position.
3. **Map-smearing collapse.** On a perfectly flat world with perfectly smooth vehicle motion,
   the sensor-fixed ground rings pull each estimate toward the previous pose while the car
   accelerates from rest. Scans then get inserted at nearly the same pose, walls smear into
   streaks along the direction of travel, and a streaked map fits "not moving" just as well as
   the truth. That's a self-reinforcing fixed point: in 2 of 4 cities the estimate
   never recovers (~18% drift), and in a third it stalls for ~30 frames before catching up. Real platforms vibrate, and ~0.1° of suspension jitter moves the
   ground ring at 30 m by about 1 m per frame, which breaks the lock. With realistic jitter, all
   4 seeds converge. Without it, drift is 9.8 ± 8.1%. The lesson: point-to-point ICP is only as
   good as the scene's world-fixed structure, and a planar, featureless ground is the worst case.
4. **The robust kernel matters most; the adaptive threshold matters little here.** Removing the
   Geman-McClure kernel raises drift from 0.29% to 33.7%. A fixed 1 m gate does just as well as
   the adaptive one on this loop, because it happens to be a good value for 13 m/s at 10 Hz. The
   adaptive threshold's real job is to adapt to unknown speeds and sensors, so it gets a proper
   test on KITTI (Day 4).

**Still open:** most of the remaining ATE (~1.5 m) builds up in the first ~15 frames, while the
car accelerates and the map is only a few scans deep (see the plot). After that, error stays
flat over 500 m. Day 3's deskewing won't fix this; a better startup is a good candidate for Day 7.

**Simulator fixes made today** (so all Day 1 numbers above were re-run):
- The sensor was mounted twice (3.46 m instead of 1.73 m). Fixed.
- The car now accelerates from rest, as in real recordings.
- The path has continuous curvature, so the yaw rate no longer jumps from 0 to 6°/frame at
  each corner.
- Pitch/roll suspension jitter was added.

## Day 1: what I learned

**1. Naive ICP on raw LiDAR scans fails.** A spinning LiDAR's beams sweep the ground in
concentric rings, and **the rings move with the sensor**. Matching scan *k* to scan *k-1*
point-to-point, thousands of ground points find "perfect" partners at zero motion, so the
estimate is pulled toward standing still.

**2. Removing the ground helps (5.8% → 2.7% drift),** but it leaves a forward bias of several
cm per frame from the same cause on walls and poles, and it throws away the z/roll/pitch
constraints. Day 2's scan-to-map registration fixes this properly.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                   # 19 tests (~1 min)
./scripts/run_all_benchmarks.sh          # every number above, 4 seeds each (~8 min)
python scripts/benchmark_synthetic.py --method kiss --out docs/try   # one run + plot
```

## Layout

```
lidar_slam/
  sim.py        procedural city + HDL-64-style ray-casting LiDAR, smooth loop, ramp, suspension jitter
  geometry.py   SE(3), Kabsch, SO(3) re-orthonormalisation, voxel downsampling
  icp.py        Day 1: point-to-point ICP (KD-tree + SVD)
  odometry.py   Day 1: scan-to-scan odometry with constant-velocity prior
  voxel_map.py  Day 2: vectorised voxel-hash local map
  kiss_icp.py   Day 2: KISS-ICP (adaptive threshold, robust Gauss-Newton ICP, pipeline)
  metrics.py    ATE, RPE, KITTI-style drift
  kitti.py      KITTI .bin / poses I/O (used from Day 4)
scripts/        benchmark_synthetic.py, run_all_benchmarks.sh, summarize.py
tests/          test_core.py (Day 1), test_kiss_icp.py (Day 2)
```

## Why a simulator first?

Real datasets have imperfect ground truth and many things going wrong at once. A simulator with
exact poses lets each day's change be isolated and measured. Day 2 showed this cuts both ways:
the simulator can also be *unrealistically hard* (perfectly flat ground, vibration-free motion),
so Day 4 checks everything on KITTI.

## License

MIT
