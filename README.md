# Probabilistic robotics, built one component at a time

Six stages that go from reading a LIDAR scan to running SLAM and comparing path planners, each one implemented from scratch in Python and ROS 2. The order is the point: every stage is a component the next one needs.

The course ended with a group final project — an autonomous maze-running robot validated on real TurtleBot4 hardware — which lives in its own repository: **[robot_maze_runner](https://github.com/martinbianchi0/robot_maze_runner)** (team of 4). **Three of the components it runs — Monte Carlo localization, FastSLAM and A\* — are the ones built here, individually, in stages 03, 05 and 06.**

Individual work, from I402 *Principios de la Robótica Autónoma* at Universidad de San Andrés.

---

## The progression

| Stage | What it implements | Form |
|---|---|---|
| [01](01-lidar-and-differential-kinematics/) | 2D transforms, LIDAR sensing, differential-drive actuation | notebook |
| [02](02-motion-models-and-bayes-filter/) | Sampling, odometry motion model, discrete Bayes filter | ROS 2 package + notebooks |
| [03](03-monte-carlo-localization/) | Particle filter with a likelihood field | ROS 2 package |
| [04](04-extended-kalman-filter/) | EKF split across two nodes, with custom messages | ROS 2 packages |
| [05](05-fastslam/) | FastSLAM with landmark detection | ROS 2 package |
| [06](06-path-planning/) | Six path planners, measured and compared | CLI + metrics |

---

### 01 · Transforms, sensing and differential drive

Affine 2D transforms — worked out by hand and scanned in — then a LIDAR scan read in the sensor frame and transformed into the global frame, then the forward kinematics of a differential-drive robot simulated over a command sequence. Runs on recorded odometry and scan data (`odom.csv`, `scan.pkl`); the figures compare the local sweep against the global reconstruction.

### 02 · Motion models and the Bayes filter

Where the probabilistic part starts. Three pieces: sampling from probability distributions (with a runtime comparison between sampling methods), an **odometry-based motion model** that propagates pose uncertainty, and a **discrete Bayes filter** producing a belief over a 1D grid. The `alpha` noise parameters are swept deliberately — the figures show what the particle cloud looks like when translational noise dominates, when angular noise dominates, when the parameters are set too low, and when they are set too high.

From here on everything is a ROS 2 package: `my_odometry` publishes its own odometry estimate, with a launch file and an RViz configuration.

### 03 · Monte Carlo localization

A particle filter over an occupancy map: particle initialization, motion propagation, weighting by a **likelihood field** computed from the map, and resampling. The figures track one run end to end — initial spread, the likelihood field itself, particle motion (with one particle traced in red), and the collapse of the cloud after sensing and resampling.

### 04 · Extended Kalman filter, split across two nodes

The EKF is not one script: prediction and correction run as **two separate ROS 2 nodes** that talk over **message types defined for this assignment** — `DeltaOdom` for the incremental motion and `Belief` for the state estimate, in a `custom_msgs` package. Landmark detection (`feature_finder.py`) feeds the correction step. The figures show the baseline, the prediction-only drift, and the correction pulling the estimate back.

### 05 · FastSLAM

Localization and mapping at the same time, with a per-particle map: `my_fastslam.py` is the largest module in the repository (~600 lines), with landmark extraction and association in `features.py` and `feature_finder.py`. A separate 1D mapping exercise (`punto1_mapeo_1d.py`) builds the intuition first. The figures show the 1D map evolving, the estimated trajectory, and the landmark estimates with their covariance ellipses.

### 06 · Six path planners, measured

Artificial potential fields, Dijkstra, A\* (weights 1, 2, 5 and 10), Theta\*, RRT and RRT\*, all on the same 2D occupancy map, all reporting the same metrics. **The framework file was provided by the course and the planners were written into it**, keeping its original structure; the command-line interface that makes the runs reproducible was added on top.

The measured trade-off, from [`resultados/metricas.csv`](06-path-planning/resultados/metricas.csv):

| Planner | Path found | Path length | Search effort | Note |
|---|---|---|---|---|
| Potential fields | **no** | — | 79 steps | stuck in a local minimum |
| Dijkstra | yes | 71.36 | 2294 expanded | 62 waypoints |
| A\* (w=1) | yes | 71.36 | **1351 expanded** | same path as Dijkstra, 41% fewer expansions |
| A\* (w=2) | yes | 73.94 | 306 expanded | |
| A\* (w=5) | yes | 76.18 | 181 expanded | |
| A\* (w=10) | yes | 99.60 | 154 expanded | 40% longer path |
| Theta\* | yes | **65.75** | 1169 expanded | shortest path, only 6 waypoints |
| RRT (3 seeds) | yes | 89.46 – 102.28 | 236 – 1526 nodes | seed-dependent |
| RRT\* | yes | 65.88 | 2049 nodes | converges near Theta\* |

Two things worth reading off that table. Raising the A\* heuristic weight buys search effort with path quality, and the exchange rate is steep at the end: from w=5 to w=10 the expansions drop by 15% while the path grows 31%. And **any-angle planning wins outright here** — Theta\* finds a shorter path than the grid-optimal Dijkstra, because it is not restricted to 8-connected grid moves.

Reproduce all of it with:

```bash
MPLBACKEND=Agg python3 -B planning_framework/planning_framework.py --algorithm all --no-show --results-dir resultados
```

---

## Provenance

Coursework, and the parts that are not mine are marked as such:

- **Not included:** the course handouts, lecture slides and exams; the vendored `turtlebot3` and `DynamixelSDK` packages the workspace depended on (they are upstream ROS 2 packages, installable from source).
- **Course-provided:** the ROS 2 package skeletons (`setup.py`, `package.xml`, `resource/`, the linter tests) come from the course template, and the planning framework in stage 06 is the course's file with the planners written into it.
- **Mine:** everything in the stage write-ups above — the motion models, the filters, the SLAM implementation, the planners, the custom message definitions, the analysis and the figures.

The stages were developed against the course's TurtleBot3 simulation packages. Real hardware — a TurtleBot4 — came in with the final project, in the other repository.
