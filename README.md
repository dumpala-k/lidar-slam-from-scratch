# LiDAR SLAM from Scratch — 7 days, 7 papers

> Building a complete LiDAR SLAM system from first principles, one research paper per day,
> with **every improvement measured** against ground truth.

Robots, AVs and drones need to know where they are without GPS. LiDAR odometry + loop closure
is the backbone of most deployed systems. This repo builds one from an empty file, with nothing
but `numpy` + `scipy`, so every line is readable, and it benchmarks each step honestly,
including what fails and why.

<p align="center"><img src="docs/day1/no_ground/trajectory.png" width="95%"></p>

## Results so far

Synthetic city loop, 400 scans of a 64-beam LiDAR, 527 m, 10 Hz, ~13 m/s, ground truth known.

| Day | Method | ATE [m] ↓ | Drift [%] ↓ | Rot. drift [°/100 m] ↓ | FPS (M3, 1 core) |
|----:|--------|---------:|-----------:|-----------------------:|----:|
| 1 | Point-to-point ICP, scan-to-scan (naive) | 49.45 | 28.43 | 11.91 | 5.0 |
| 1 | + crude ground removal | **6.21** | **3.57** | **1.85** | 7.5 |
| 2 | KISS-ICP: voxel-hash local map, adaptive threshold, robust kernel | – | – | – | – |
| 3 | Motion compensation (deskewing) on skewed scans | – | – | – | – |
| 4 | Real data: KITTI odometry benchmark | – | – | – | – |
| 5 | Scan Context place recognition | – | – | – | – |
| 6 | Pose-graph optimisation (loop closure) | – | – | – | – |
| 7 | Full system, ablations, demo | – | – | – | – |

## Roadmap — one paper per day

| Day | Problem | Paper |
|----:|---------|-------|
| 1 ✅ | Baseline odometry + a simulator with perfect ground truth | Besl & McKay, *A Method for Registration of 3-D Shapes*, TPAMI 1992 |
| 2 | Drift from scan-to-scan matching and hand-tuned thresholds | Vizzo et al., *KISS-ICP: In Defense of Point-to-Point ICP*, RA-L 2023 |
| 3 | Rolling-shutter distortion of spinning LiDARs | Constant-velocity deskewing (KISS-ICP §III-A); Dellenbach et al., *CT-ICP*, ICRA 2022 |
| 4 | Does it work on real data? | Geiger et al., *Are we ready for Autonomous Driving? KITTI*, CVPR 2012 |
| 5 | Recognising a revisited place | Kim & Kim, *Scan Context*, IROS 2018 |
| 6 | Closing the loop: global consistency | Grisetti et al., *A Tutorial on Graph-Based SLAM*, 2010 |
| 7 | Putting it together | Ablations, failure analysis, demo video |

## Day 1: what I learned

**1. Naive ICP on raw LiDAR scans fails badly (28% drift).** A spinning LiDAR's beams sweep the
ground in concentric rings, and **the rings move with the sensor**. Matching scan *k* to scan
*k-1* point-to-point, thousands of ground points find "perfect" partners at zero motion, so the
estimate is pulled toward standing still. That's why the naive trajectory folds in on itself.

**2. Removing the ground fixes most of it (3.6% drift).** The remaining error is a systematic
forward bias of about 8–11 cm per frame. It comes from the same cause on walls and poles: sparse,
sensor-fixed sampling makes nearest-neighbour correspondences biased. The single-pair test
in [`tests/test_core.py`](tests/test_core.py) pins this down.

**3. Ground removal is a hack.** It throws away the constraints on z, roll and pitch. Day 2
replaces it with KISS-ICP's *scan-to-local-map* registration: a map built from many scans is
dense, so the sensor-fixed ring pattern stops dominating the correspondences.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                             # 9 tests
python scripts/benchmark_synthetic.py --out docs/day1/naive
python scripts/benchmark_synthetic.py --ground-z -1.5 --out docs/day1/no_ground
```

## Layout

```
lidar_slam/
  sim.py        procedural city + HDL-64-style ray-casting LiDAR (boxes, poles, ground, noise, dropout)
  geometry.py   SE(3), Kabsch/Umeyama, voxel downsampling
  icp.py        point-to-point ICP (KD-tree)
  odometry.py   scan-to-scan odometry with constant-velocity prior
  metrics.py    ATE, RPE, KITTI-style drift
  kitti.py      KITTI .bin / poses I/O (used from Day 4)
scripts/benchmark_synthetic.py
tests/
```

## Why a simulator first?

Real datasets have imperfect ground truth and many things going wrong at once. A simulator with
exact poses lets each day's change be isolated and measured. Day 4 then checks that the gains
carry over to KITTI.

## License

MIT
