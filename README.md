# Probabilistic robotics, built one component at a time

Six stages that go from reading a LIDAR scan to running SLAM and comparing path planners. The order is the point: every stage is a component the next one needs.

This is coursework, and the course is structured the way robotics courses usually are: it hands out the ROS 2 package, the simulation and the visualization, and specifies which functions you have to write. What is mine is the estimation code inside them — the likelihood field, the particle filter, both EKF Jacobians, the per-particle landmark filters, the planners. Each stage below says which. [Provenance](#provenance) has the full split.

The course ended with a group final project — an autonomous maze-running robot validated on real TurtleBot4 hardware — which lives in its own repository: **[robot_maze_runner](https://github.com/martinbianchi0/robot_maze_runner)** (team of 4). Its Monte Carlo localization and its A\* planner are the ones built here, individually, in stages 03 and 06. Its SLAM is FastSLAM as well, but **grid-based**, where stage 05 is the **landmark-based** version: the algorithm family carries over, the map representation does not.

Individual work, from I402 *Principios de la Robótica Autónoma* at Universidad de San Andrés.

---

## The progression

| Stage | What I implemented | Form |
|---|---|---|
| [01](01-lidar-and-differential-kinematics/) | 2D transforms, LIDAR sensing, differential-drive actuation | notebook |
| [02](02-motion-models-and-bayes-filter/) | Sampling, odometry motion model, discrete Bayes filter | notebooks + ROS 2 package |
| [03](03-monte-carlo-localization/) | Likelihood field, particle motion, weighting, resampling | ROS 2 package |
| [04](04-extended-kalman-filter/) | EKF prediction and correction, as two nodes | ROS 2 packages |
| [05](05-fastslam/) | Landmark FastSLAM with a per-particle map | ROS 2 package |
| [06](06-path-planning/) | Six path planners, measured and compared | CLI + metrics |

---

### 01 · Transforms, sensing and differential drive

Affine 2D transforms — worked out by hand and scanned in, which the handout explicitly allows — then a LIDAR scan read in the sensor frame and transformed into the global frame, then the forward kinematics of a differential-drive robot simulated over a command sequence. The odometry and scan data (`odom.csv`, `scan.pkl`) came with the assignment and are from the real robot; so did the LIDAR-to-robot transform and the seven wheel-velocity commands. Mine is the derivation, the `diffdrive` function and the plots: the figures compare the local sweep against the global reconstruction. All in one notebook, no ROS yet.

### 02 · Motion models and the Bayes filter

Where the probabilistic part starts. Three pieces, all mine and all in the notebooks: sampling from a normal distribution three different ways using only uniform samples — summing twelve uniforms, rejection sampling and Box–Muller — timed against each other and against `numpy.random.normal`; an **odometry-based motion model** that propagates pose uncertainty, evaluated over 5000 samples; and a **discrete Bayes filter** over a bounded 1D grid of 20 cells, with the asymmetric move model and the edge cases at the boundaries.

The ROS 2 side of this stage is the course's `tp2` package. The handout says to unzip it and complete `odometry_motion_model` inside its `robot_functions.py` — that function is mine, the node, its launch file and its RViz configuration came with the package. The `alpha` noise parameters are swept through the launch argument the handout documents, and the figures show what the particle cloud looks like when translational noise dominates, when angular noise dominates, when the parameters are set too low and when they are set too high.

### 03 · Monte Carlo localization

A particle filter over an occupancy map, written into the course's `tp3` package. Four things were mine to write, and they are the filter: the **likelihood field** — `map_callback` in `likelihood.py`, turning the raw occupancy grid into a probability grid — the particle motion with odometry noise, `get_selected_state` (how you collapse a particle cloud into one pose estimate, left to the student), and `update_particles`, which does the sensor model, the weighting and the resampling. The provided `robot_functions.py` came with the `particle` class already defined.

The figures track one run end to end: initial spread, the likelihood field itself, particle motion (with one particle traced in red), and the collapse of the cloud after sensing and resampling.

### 04 · Extended Kalman filter, split across two nodes

Two nodes, because that is how the assignment is specified: `prediction_node.py` computes the motion Jacobian **G**t and propagates the belief, `correction_node.py` computes the measurement Jacobian **H**t and corrects it against observed landmarks. Both are mine. They talk over the `/belief` topic using the `custom_msgs` package that came with the assignment — `DeltaOdom` and `Belief`, whose fields the handout specifies — and the initialization node `my_ekf.py`, the launch file and the RViz configuration came with it too.

The figures show the baseline, the prediction-only drift with its covariance ellipse growing, and the correction pulling the estimate back onto the real trajectory.

### 05 · FastSLAM

Localization and mapping at once, and the structure is the point: `my_fastslam.py` is a Rao-Blackwellized particle filter, so **every particle carries its own map** — a dictionary of landmarks, each one its own 2×2 EKF with a mean and a covariance, deep-copied when the particle is copied. What I wrote is that filter: landmark initialization from the first sighting, the per-landmark EKF update, the observation model that turns residuals into particle weights, and systematic resampling.

What I did not write, and what the assignment hands over: the observations themselves. They arrive as range and bearing, and the handout states outright that *"se asume que los landmarks son identificables por lo que el problema de asociación de datos está resuelto"* — the correspondence is given, so there is no data association here. `features.py` and `feature_finder.py` are the course's files, carried over from stage 04, which take landmark positions from the map and synthesise noisy range/bearing readings; my changes to them are small ones (latched QoS so a late subscriber still receives the map, float casts, a smaller noise sigma). The two RViz marker helpers inside `my_fastslam.py` are the handout's code as well. The launch file and the RViz configuration for this stage *are* mine — the handout asks for both.

The assignment's first exercise, kept here as `punto1_mapeo_1d.py`, builds the intuition before any of that: occupancy grid mapping with known poses over a 2 m one-dimensional world, using the inverse sensor model on the ten range measurements the handout specifies. The figures show that 1D map evolving, the estimated trajectory, and the landmark estimates with their covariance ellipses.

### 06 · Six path planners, measured

Artificial potential fields, Dijkstra, A\* (weights 1, 2, 5 and 10), Theta\*, RRT and RRT\*, all on the same 2D occupancy map, all reporting the same metrics. **The framework file was provided by the course and the planners were written into it**, keeping its original structure; the command-line interface that makes the runs reproducible was added on top. Each algorithm was taught as numbered pseudocode in the course tutorial — that is the level at which it was handed over, no planner code — and this is the one stage with no written handout in the archive, so the framework attribution rests on my own notes from the time rather than on a course document.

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

The split below is not read off the code — it is what the course handouts say was provided and what they say to complete.

**Course-provided.** In stage 01, the odometry and scan data, the LIDAR mounting transform and the command sequence. From stage 02 on, the ROS 2 packages themselves: the skeletons (`setup.py`, `package.xml`, `resource/`, the linter tests), and beyond the skeletons —

- stage 02: the whole `tp2` package including the `my_odometry` node, its launch file and its RViz configuration (*"descompriman el archivo y colóquenlo junto a sus otros paquetes de ROS"*), plus the `robot_functions.py` in which one function was to be completed;
- stage 03: the `tp3` package, its launch file and RViz configuration, `likelihood.py` with the callback left empty, and `robot_functions.py` with the `particle` class already written;
- stage 04: the `custom_msgs` package (`DeltaOdom`, `Belief`), the `my_ekf.py` initialization node, the launch file, the RViz configuration, and `features.py` / `feature_finder.py`;
- stage 05: `features.py` and `feature_finder.py` again, and the two RViz marker helpers quoted in the handout;
- stage 06: the planning framework file, with the planners written into it, and the pseudocode for each algorithm.

The handouts for stages 02–05 are the source for all of the above; they say what was provided and what was to be completed. Stage 06 has no written handout in the archive, so its line is the weakest one here.

**Mine.** The estimation code, stage by stage: the derivations, `diffdrive` and the plots of stage 01; the three samplers, the motion model, the Bayes filter and `odometry_motion_model` in stage 02; the likelihood field, particle motion, `get_selected_state` and `update_particles` in stage 03; both EKF nodes with their Jacobians in stage 04; the FastSLAM filter — per-particle landmark EKFs, weighting, systematic resampling — plus this stage's launch file and RViz configuration in stage 05; the six planners and the CLI in stage 06. Every figure and every number.

**Not included.** The course handouts, lecture slides and exams; the vendored `turtlebot3` and `DynamixelSDK` packages the workspace depended on (they are upstream ROS 2 packages, installable from source).

The stages were developed against the course's TurtleBot3 simulation packages. Real hardware — a TurtleBot4 — came in with the final project, in the other repository.
