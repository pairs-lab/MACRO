# MARCO: Mission-Aware Runtime Coordination over Task Graphs for Multi-Robot Systems

**IEEE Transactions on Automation Science and Engineering (under review)** | [Paper (coming soon)]()

<p align="center"><img src="media/overview.png" alt="MARCO overview" width="432"></p>

When robots meet in a narrow passage, MARCO decides who waits or moves aside by the effect on the
whole mission, not only on the robots involved.

- **Chain-BnB** assigns the dependency chains of a task graph to the robots before execution.
- **MDGS** resolves each conflict online: it builds a few complete resolutions (wait, reroute, or
  several robots moving aside in turn), predicts the remaining mission time of each, and executes
  the best one.

## Installation

Tested on Ubuntu 22.04 with Python 3.10. A C++17 compiler is required.

```bash
git clone https://github.com/pairs-lab/MACRO.git && cd MACRO
pip install -r requirements.txt pybind11
pip install --no-build-isolation ./native/chain_bnb ./native/grid_geometry
```

## Run

```bash
python main.py map1 scene1                                # Rooms 1-4: map1-map4, scene1-scene5
python main.py map3 scene1 --policy local_distance        # a baseline selection rule
python main.py map5 scene1 --speed 1 --planner-workers 1  # T-junction demo
```

Space pauses, R restarts, Q quits. See `python main.py --help` for all options.

## Other environments

```bash
pip install -r requirements-ai2thor.txt && python run_ai2thor.py map1   # AI2-THOR
bash run_ros2.sh                                                         # ROS 2 / Nav2 in Gazebo
```

See [src/simulations/ros2/README.md](src/simulations/ros2/README.md) for the ROS 2 setup.

## Code structure

The blocks A–H follow Fig. 1 of the paper.

| Path | Block | Paper | Contents |
|---|---|---|---|
| `src/LLM/` | A–B | IV-D | Instruction → task DAG (LLM front end) |
| `src/core/assignment.py` | C | V-A | Dependency chains, plan evaluation, greedy incumbent |
| `src/core/assignment_cpp.py`, `native/chain_bnb/` | C | V-B | Chain-BnB search with its lower bounds (C++) |
| `src/simulations/grid/app.py` | D | V-C | Dependency-aware parallel execution, event-triggered dispatch |
| `src/core/coordination/dynamic_collision.py` | E | VI-A | Swept-disc conflict detection and conflict groups |
| `src/core/dag_priority.py` | E | VI-A | Priority hypotheses H(R_h) |
| `src/core/coordination/coordinator.py` | E | VI | Conflict-group snapshot, enabling robots, entry to MDGS |
| `src/core/coordination/mdgs.py` | E, G, H | VI-B–D | Branch generation, clearance cost C_clear and Top-K, longest-path score, selection |
| `src/core/coordination/clearance_geometry.py`, `native/grid_geometry/` | E | VI-B | Clearance margins, swept corridors and A* (C++) |
| `src/core/coordination/dynamic_release.py`, `release_events.py`, `anticipated_delay.py` | F | VI-C | Branch prediction: release times, rank κ, delays within τ_hor |
| `src/simulations/ai2thor/`, `src/simulations/ros2/` | — | VII-D | AI2-THOR and ROS 2 / Nav2 adapters |
| `maps/`, `tools/maps/` | — | VII-A | Maps, missions and map tools |

## Citation

```bibtex
@article{marco2026,
  title   = {{MARCO}: Mission-Aware Runtime Coordination over Task Graphs for Multi-Robot Systems},
  author  = {},
  journal = {IEEE Transactions on Automation Science and Engineering},
  year    = {2026},
  note    = {under review}
}
```
