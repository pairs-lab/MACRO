# MARCO: Mission-Aware Runtime Coordination over Task Graphs for Multi-Robot Systems

**IEEE Transactions on Automation Science and Engineering (under review)** | [Paper (coming soon)]()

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

## Code

| Folder | Contents |
|---|---|
| `src/core/` | Chain-BnB and MDGS, independent of any simulator |
| `src/simulations/` | Grid, AI2-THOR and ROS 2 adapters |
| `native/` | C++ search and geometry kernels |
| `maps/` | Maps and missions |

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
