"""Animated standalone grid simulation; no Unity or AI2-THOR imports."""

from __future__ import annotations

import math
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from contextlib import redirect_stdout
import io
from multiprocessing import get_context
from types import SimpleNamespace

import cv2

from core import optimize_task_assignments

from core.coordination.dynamic_collision import (
    check_dynamic_robot_collisions,
    swept_robot_corridor,
    swept_separation,
)
from core.coordination.planner import (
    dynamic_replan_candidates,
    path_length,
    preferred_path_to_object,
)
from core.coordination.mdgs import (
    _path_conflict,
    _route_exits_without_reentry,
    mdgs_resolve,
)
from .world import load_world
from core.coordination.release_events import (
    continuation_motion_is_clear, priority_motion_is_clear, distance_prefix,
    choose_continuation_route, wait_for_nominal_is_better,
)


from core.models import RobotState
from core.coordination.coordinator import (
    compute_conflict_plan, _make_release_refiner, _snapshot_remaining_path,
    _all_robot_protected_paths, _route_clears_protected_corridors, resolve_with_grant,
)
from .navigation import GridDistanceOracle

# Times the oldest priority grant may be overtaken before it is enforced.
GRANT_PREEMPTION_LIMIT = 1
from .renderer import GridRenderer


def _compute_conflict_plan(**kwargs):
    """Bind grid execution timing to the shared snapshot-only coordinator."""
    return compute_conflict_plan(local_resolution_time_evaluator=_local_resolution_time, **kwargs)

WINDOW_NAME = "Standalone Multi-Robot Grid Simulation"
_DEFAULT_COLORS = ((50, 80, 240), (235, 140, 30), (60, 190, 70))
PATH_PREVIEW_SECONDS = 0.0


class GridSimulation(GridRenderer):
    def __init__(self, world_file, width=1400, height=760, speed=8.0,
                 selection_policy="marco", async_planning=True,
                 initial_world=None, assignment_result=None,
                 use_dag_priority=True, incremental_dag_evaluation=True,
                 anticipated_delay_horizon=5., preserve_priority_corridor=True,
                 use_release_prediction=True, release_prediction_model="dynamic_events_guarded",
                 planner_workers=None, hypothesis_workers=1,
                 allow_composed_clearance=True, use_grants=True,
                 grant_preemption_limit=GRANT_PREEMPTION_LIMIT):
        if not isinstance(hypothesis_workers, int) or hypothesis_workers < 1:
            raise ValueError("hypothesis_workers must be a positive integer")
        self.hypothesis_workers = hypothesis_workers
        # Ablation switch: False keeps only single-robot interventions.
        self.allow_composed_clearance = bool(allow_composed_clearance)
        # Liveness rule: the oldest priority grant is never revoked (MARCO only).
        self.use_grants = bool(use_grants) and selection_policy == "marco"
        self.grant_preemption_limit = int(grant_preemption_limit)
        if planner_workers is not None and planner_workers < 1:
            raise ValueError("planner_workers must be positive")
        if selection_policy not in {"marco", "local_distance", "local_delay", "reroute_only", "downstream_priority"}:
            raise ValueError(f"Unknown policy: {selection_policy}")
        self.selection_policy = selection_policy
        self.use_dag_priority = bool(use_dag_priority)
        self.incremental_dag_evaluation = bool(incremental_dag_evaluation)
        self.preserve_priority_corridor = bool(preserve_priority_corridor)
        self.use_release_prediction = bool(use_release_prediction)
        if release_prediction_model != "dynamic_events_guarded":
            raise ValueError("Unknown release_prediction_model")
        if release_prediction_model.startswith("dynamic_events") and not 3 <= anticipated_delay_horizon <= 5:
            raise ValueError("Dynamic release horizon must be between 3 and 5 seconds")
        self.release_prediction_model = release_prediction_model
        self.anticipated_delay_horizon = float(anticipated_delay_horizon)
        if not 0 < self.anticipated_delay_horizon <= 5:
            raise ValueError("Anticipated reservation horizon must be in (0, 5] seconds")
        self.world = deepcopy(initial_world) if initial_world is not None else load_world(world_file)
        self.width = int(width)
        self.height = int(height)
        self.map_width = int(self.width * 0.70)
        self.dag_left = self.map_width
        self.steps_per_second = float(speed)
        self.show_paths = True
        self.paused = False
        self.hover_cell = None
        self.selected_cell = None
        self.margin = 28
        xs = [cell[0] for cell in self.world.free_cells]
        zs = [cell[1] for cell in self.world.free_cells]
        self.bounds = min(xs), max(xs), min(zs), max(zs)
        self.scale = min(
            (self.map_width - 2 * self.margin)
            / (self.bounds[1] - self.bounds[0] + 1),
            (self.height - 2 * self.margin) / (self.bounds[3] - self.bounds[2] + 1),
        )
        self.offset_x = (
            self.map_width
            - (self.bounds[1] - self.bounds[0] + 1) * self.scale
        ) / 2
        self.offset_y = (
            self.height - (self.bounds[3] - self.bounds[2] + 1) * self.scale
        ) / 2
        self.background = self._draw_map()
        if assignment_result is not None:
            self.assignment_result = deepcopy(assignment_result)
        elif self.world.tasks and all(
            len(task["candidate"]) == 1 for task in self.world.tasks
        ):
            # An all-singleton scene is an explicit experimental assignment,
            # including legitimate place-then-pick handoffs between robots.
            # Do not reject it through the optimizer's no-handoff search rule.
            self.assignment_result = {
                "assignment": {
                    task["id"]: task["candidate"][0]
                    for task in self.world.tasks
                },
                "makespan": math.nan,
                "total_distance": math.nan,
                "assignment_search": {
                    "fixed": True,
                    "chain_order": [[task["id"]] for task in self.world.tasks],
                    "raw_combinations": 1,
                    "chain_combinations": 1,
                    "expanded_nodes": 0,
                    "bound_pruned": 0,
                    "handoff_pruned": 0,
                },
            }
        else:
            self.assignment_result = optimize_task_assignments(
                list(self.world.tasks),
                GridDistanceOracle(self.world),
                robot_speed=self.world.grid_size * self.steps_per_second,
                service_time=None,
            )
        self.tasks = tuple(
            {
                **task,
                "robot": self.assignment_result["assignment"][task["id"]],
            }
            for task in self.world.tasks
        )
        self.robots = []
        self.objects = {}
        self.task_status = {}
        self.async_conflict_planning = async_planning
        self._planner_executor = ProcessPoolExecutor(
            max_workers=(planner_workers if planner_workers is not None
                         else max(1, len(self.world.robots))),
            mp_context=get_context("spawn"),
        )
        self._planning_generation = 0
        self.pending_conflict_plans = {}
        self._next_planning_id = 1
        self._print_assignment_summary()
        self.reset()


    def reset(self):
        for pending in getattr(self, "pending_conflict_plans", {}).values():
            pending["future"].cancel()
        self._planning_generation = (
            getattr(self, "_planning_generation", 0) + 1
        )
        self.pending_conflict_plans = {}
        self._next_planning_id = 1
        self.paused = False
        self.active_resolutions = {}
        self._service_choice_cache = {}
        self._unresolved_conflicts = {}
        self.grants = {}
        self.grant_preemptions = {}
        self.grant_stats = dict(granted=0, forced=0, overrides=0, preemptions=0, unresolved_holds=0)
        self._release_prediction_disabled = False
        self.service_decision_history = []
        self.resolution_history = []
        self.conflict_events = []
        self.planning_wall_time_s = 0.0
        # Simulated mission clock used only by benchmark diagnostics.
        self.simulation_time_s = 0.0
        self._next_resolution_id = 1
        self.objects = deepcopy(self.world.objects)
        for item in self.objects.values():
            item["visible"] = True
            item["is_on"] = False
        self.task_status = {task["id"]: "pending" for task in self.tasks}
        self.robots = []
        for index, definition in enumerate(self.world.robots):
            start = definition["start_cell"]
            color = tuple(definition.get("color_bgr", _DEFAULT_COLORS[index % 3]))
            self.robots.append(
                RobotState(definition["id"], start, color)
            )
        self._start_ready_tasks()

    def _print_assignment_summary(self):
        print("\n=== SHARED GLOBAL ASSIGNMENT SEARCH ===")
        stats = self.assignment_result["assignment_search"]
        if stats.get("fixed"):
            final = ", ".join(
                f"T{task_id}->{robot}"
                for task_id, robot in sorted(
                    self.assignment_result["assignment"].items()
                )
            )
            print("Fixed singleton assignment supplied by the scenario.")
            print(f"Final assignment: {final}\n")
            return
        chains = " | ".join(
            "->".join(f"T{task_id}" for task_id in chain)
            for chain in stats["chain_order"]
        )
        print(
            f"Chains: {chains}; raw={stats['raw_combinations']}, "
            f"chain-combinations={stats['chain_combinations']}, "
            f"expanded={stats['expanded_nodes']}, "
            f"bound-pruned={stats['bound_pruned']}, "
            f"handoff-pruned={stats['handoff_pruned']}"
        )
        print(
            f"Selected: makespan={self.assignment_result['makespan']:.2f}s, "
            f"distance={self.assignment_result['total_distance']:.2f}m"
        )
        final = ", ".join(
            f"T{task_id}->{robot}"
            for task_id, robot in sorted(
                self.assignment_result["assignment"].items()
            )
        )
        print(f"Final assignment: {final}")
        print("Executing the optimized assignment.\n")

    def _robot(self, robot_id):
        return next(robot for robot in self.robots if robot.robot_id == robot_id)

    @staticmethod
    def _destination_name(task):
        return task.get("target") if task["action"] == "place" else task["object"]

    def _start_ready_tasks(self):
        """Assign at most one dependency-ready task to every idle robot."""
        reserved = self._reserved_robot_ids()
        for robot in self.robots:
            if robot.phase != "idle" or robot.robot_id in reserved:
                continue
            task = next(
                (
                    task
                    for task in self.tasks
                    if task["robot"] == robot.robot_id
                    and self.task_status[task["id"]] == "pending"
                    and all(
                        self.task_status.get(dependency) == "completed"
                        for dependency in task["node"]
                    )
                ),
                None,
            )
            if task is None:
                continue
            destination = self.objects[self._destination_name(task)]
            path = preferred_path_to_object(
                self.world.navigation_cells,
                robot.cell,
                destination["cells"],
                interaction_cells=destination.get("interaction_cells"),
                robot_speed=self.steps_per_second,
                candidate_count=3,
            )
            if path is None:
                raise RuntimeError(
                    f"No A* path for {robot.robot_id} to "
                    f"{self._destination_name(task)}"
                )
            robot.current_task = task
            robot.goal = path[-1]
            robot.path = path
            robot.path_index = 0
            robot.phase = "preview"
            robot.preview_remaining = PATH_PREVIEW_SECONDS
            self.task_status[task["id"]] = "planned"
            print(
                f"Preferred path for T{task['id']} / {robot.robot_id}: "
                f"{len(path)} cells; previewing for "
                f"{PATH_PREVIEW_SECONDS:.1f}s"
            )

    def _reserved_robot_ids(self):
        active = set()
        for resolution in self.active_resolutions.values():
            participants = set(resolution["participants"])
            participants.difference_update(resolution.get("fixed_service_robots", ()))
            if resolution.get("kind") == "yield_wait":
                participants.discard(resolution.get("priority_robot"))
            active.update(participants)
        pending = {
            robot_id
            for plan in getattr(self, "pending_conflict_plans", {}).values()
            for robot_id in plan["participants"]
        }
        return active | pending

    def _overlapping_pending_plan_ids(self, robot_ids):
        requested = set(robot_ids)
        return [
            planning_id
            for planning_id, pending in getattr(
                self,
                "pending_conflict_plans",
                {},
            ).items()
            if pending["participants"] & requested
        ]

    def _cancel_pending_plans(self, planning_ids):
        participants = set()
        for planning_id in planning_ids:
            pending = self.pending_conflict_plans.pop(planning_id)
            participants.update(pending["participants"])
            pending["future"].cancel()
            self._restore_pending_phases(pending)
            print(f"Merged conflict cancels pending planner P{planning_id}")
        return participants

    def _overlapping_resolution_ids(self, robot_ids):
        return [
            resolution_id
            for resolution_id, resolution in self.active_resolutions.items()
            if resolution["participants"] & set(robot_ids)
        ]

    def _cancel_resolutions(self, resolution_ids):
        """Cancel interacting local plans and return their participant union."""
        participants = set()
        for resolution_id in resolution_ids:
            resolution = self.active_resolutions.pop(resolution_id)
            participants.update(resolution["participants"])
            for robot_id in resolution["participants"]:
                robot = self._robot(robot_id)
                robot.waiting_for = None
                if robot.current_task is None:
                    robot.path = [robot.cell]
                    robot.path_index = 0
                    robot.goal = None
                    robot.phase = "idle"
                elif robot.phase == "acting":
                    robot.path = [robot.cell]
                    robot.path_index = 0
                else:
                    destination = self.objects[
                        self._destination_name(robot.current_task)
                    ]
                    route = preferred_path_to_object(
                        self.world.navigation_cells,
                        robot.cell,
                        destination["cells"],
                        interaction_cells=destination.get("interaction_cells"),
                        robot_speed=self.steps_per_second,
                        candidate_count=3,
                    )
                    if route is None:
                        raise RuntimeError(
                            f"Cannot restore task path for {robot.robot_id} "
                            "while merging conflict resolutions"
                        )
                    robot.path = list(route)
                    robot.path_index = 0
                    robot.goal = route[-1]
                    robot.phase = "moving"
                    self.task_status[robot.current_task["id"]] = "running"
            print(f"Merged conflict cancels local resolution C{resolution_id}")
        return participants

    def _begin_reroute_plan(self, plan, cluster_ids):
        """Execute the short-replan candidate selected by optimize()."""
        worker_id = plan["rerouted_agents"][0]
        worker = self._robot(worker_id)
        replanned = list(plan["preferred_paths"][worker_id])
        resolution_id = self._next_resolution_id
        self._next_resolution_id += 1
        participants = set(cluster_ids)
        held_phases = {
            robot_id: self._robot(robot_id).phase
            for robot_id in participants - {worker_id}
            if self._robot(robot_id).phase in {"moving", "preview"}
        }
        self.active_resolutions[resolution_id] = {
            "kind": "reroute",
            "steps": [],
            "index": 0,
            "preferred_paths": {worker.robot_id: list(replanned)},
            "participants": participants,
            "working_ids": {worker_id},
            "held_phases": held_phases,
            "original_goals": {
                robot_id: self._robot(robot_id).goal
                for robot_id in participants
            },
        }
        for robot_id in held_phases:
            blocker = self._robot(robot_id)
            blocker.phase = "waiting"
            blocker.waiting_for = f"reroute-{resolution_id}"
        if not hasattr(self, "resolution_history"):
            self.resolution_history = []
        self.resolution_history.append(
            {
                "resolution_id": resolution_id,
                "strategy": plan.get("strategy", "short_replan"),
                "intervention_type": plan.get("strategy", "short_replan"),
                "selected_candidate": plan.get("candidate_id"),
                "selected_hypothesis": plan["selected_hypothesis"],
                "estimated_makespan": plan["estimated_makespan"],
                "total_distance": plan["total_distance"],
                "additional_distance": plan.get(
                    "additional_distance",
                    plan["total_distance"],
                ),
                "total_delay": plan["total_delay"],
                "local_resolution_delay": plan.get(
                    "local_resolution_delay", 0.0
                ),
                "local_resolution_distance": plan.get(
                    "local_resolution_distance",
                    plan["total_distance"],
                ),
                "search_stats": plan.get("search_stats", {}),
            }
        )
        worker.path = list(replanned)
        worker.path_index = 0
        worker.phase = "moving"
        self.task_status[worker.current_task["id"]] = "running"
        self._print_resolution_candidates(resolution_id, plan)
        print(
            f"C{resolution_id} optimize selected short replan for "
            f"{worker_id}: makespan={plan['estimated_makespan']:.2f}s, "
            f"distance={plan['total_distance']:.2f}m, "
            f"delay={plan['total_delay']:.2f}s"
        )
        return resolution_id

    @staticmethod
    def _print_resolution_candidates(resolution_id, plan):
        """Expose local cost versus remaining-DAG cost for experiments."""
        candidates = plan.get("search_stats", {}).get(
            "candidate_evaluations",
            (),
        )
        for candidate in candidates:
            print(
                f"C{resolution_id} candidate "
                f"{candidate['hypothesis']}/{candidate['strategy']}: "
                f"local={candidate['local_resolution_distance']:.2f}m, "
                "local-delay="
                f"{candidate.get('local_resolution_delay', 0.0):.2f}s, "
                f"DAG-makespan={candidate['estimated_makespan']:.2f}s, "
                f"mission-distance={candidate['total_distance']:.2f}m, "
                "extra-distance="
                f"{candidate.get('additional_distance', candidate['total_distance']):.2f}m"
            )

    def _release_separated_reroutes(self):
        """Release reroutes after both bodies and remaining paths are clear.

        Keeping the resolution active suppresses duplicate hypotheses for the
        same encounter.  A held robot is released before the rerouted worker
        reaches its task whenever their remaining timed paths are already
        conflict-free.
        """
        clearance_cells = (
            2.0 * self.world.robot_radius / self.world.grid_size
        )
        completed = []
        for resolution_id, resolution in self.active_resolutions.items():
            if resolution.get("kind") != "reroute":
                continue
            participants = resolution["participants"]
            separated = all(
                math.dist(self._robot(worker_id).cell, self._robot(other_id).cell)
                > clearance_cells
                for worker_id in resolution["working_ids"]
                for other_id in participants - resolution["working_ids"]
            )
            remaining_paths_clear = all(
                not self._remaining_paths_conflict(
                    self._robot(worker_id),
                    self._robot(other_id),
                    clearance_cells,
                )
                for worker_id in resolution["working_ids"]
                for other_id in participants - resolution["working_ids"]
            )
            if (
                separated
                and not remaining_paths_clear
                and not resolution.get("path_hold_reported")
            ):
                resolution["path_hold_reported"] = True
                print(
                    f"C{resolution_id} bodies clear; reservation remains "
                    "active until remaining paths are conflict-free"
                )
            if separated and remaining_paths_clear:
                completed.append(resolution_id)
        for resolution_id in completed:
            resolution = self.active_resolutions.pop(resolution_id)
            for robot_id, phase in resolution.get("held_phases", {}).items():
                robot = self._robot(robot_id)
                if (
                    robot.phase == "waiting"
                    and robot.waiting_for == f"reroute-{resolution_id}"
                ):
                    robot.phase = phase
                    robot.waiting_for = None
            print(f"C{resolution_id} short replan cleared the contact cluster")
        if completed:
            self._start_ready_tasks()

    @staticmethod
    def _remaining_path(robot):
        """Return a live route beginning exactly at the robot's current cell."""
        if not robot.path:
            return [robot.cell]
        route = list(robot.path[robot.path_index:])
        if not route:
            return [robot.cell]
        if route[0] != robot.cell:
            route.insert(0, robot.cell)
        return route

    def _remaining_paths_conflict(self, first, second, clearance_cells):
        """Check overlap of full footprint-wide remaining path corridors.

        This is intentionally spatial rather than time-indexed: two robots
        are not released merely because they would reach the same narrow
        corridor at slightly different predicted times.
        """
        return _path_conflict(
            self._remaining_path(first),
            self._remaining_path(second),
            clearance_cells,
        )

    @staticmethod
    def _planning_signature(robot):
        task_id = None if robot.current_task is None else robot.current_task["id"]
        return robot.cell, task_id, robot.goal, robot.carrying

    def _submit_conflict_plan(self, cluster):
        """Freeze one contact component and plan for it off the main loop."""
        planning_id = self._next_planning_id
        self._next_planning_id += 1
        participants = {robot.robot_id for robot in cluster}
        signatures = {
            robot.robot_id: self._planning_signature(robot)
            for robot in cluster
        }
        original_phases = {
            robot.robot_id: robot.phase for robot in cluster
        }
        external_paths = self._parallel_protected_paths(participants)
        future = self._planner_executor.submit(
            _compute_conflict_plan,
            cluster=deepcopy(cluster),
            dag_robots=deepcopy(self.robots),
            tasks=deepcopy(self.tasks),
            task_status=deepcopy(self.task_status),
            objects=deepcopy(self.objects),
            navigation_cells=self.world.navigation_cells,
            robot_radius=self.world.robot_radius,
            grid_size=self.world.grid_size,
            speed_cells_per_second=self.steps_per_second,
            selection_policy=self.selection_policy,
            planning_timeout_s=getattr(self, "planning_timeout_s", None),
            use_dag_priority=getattr(self, "use_dag_priority", True),
            incremental_dag_evaluation=getattr(
                self, "incremental_dag_evaluation", True
            ),

            anticipated_delay_horizon=getattr(self, "anticipated_delay_horizon", 5.),
            preserve_priority_corridor=getattr(self, "preserve_priority_corridor", True),
            use_release_prediction=(getattr(self, "use_release_prediction", True)
                                    and not getattr(self,"_release_prediction_disabled",False)),
            release_prediction_model=getattr(self, "release_prediction_model", "dynamic_events_guarded"),
            hypothesis_workers=getattr(self, "hypothesis_workers", 1),
            allow_composed_clearance=getattr(self, "allow_composed_clearance", True),
            non_enabling_robot_ids=self._reserved_robot_ids(),
            forced_priority_id=self._grant_holder(participants),

            parallel_reserved_paths={
                (rid, index): route for rid, routes in external_paths.items()
                for index, route in enumerate(routes)
            },
        )
        self.pending_conflict_plans[planning_id] = {
            "future": future,
            "participants": participants,
            "signatures": signatures,
            "original_phases": original_phases,
            "generation": self._planning_generation,
            "external_paths": external_paths,
        }
        for robot in cluster:
            if robot.current_task is not None and robot.phase != "acting":
                robot.phase = "waiting"
                robot.waiting_for = "conflict-planner"
        print(
            f"P{planning_id} planning asynchronously for "
            + ", ".join(sorted(participants))
        )
        return planning_id

    def _parallel_protected_paths(self, participants):
        """Reserve live routes and all unexecuted staging/continuation routes.

        A different component may have committed a repair while this worker
        was planning. Its future staging route matters, not just its body.
        """
        paths = {rid: [route] for rid, route in
                 _all_robot_protected_paths(self.robots, participants).items()}
        for resolution in getattr(self, "active_resolutions", {}).values():
            for rid, route in resolution.get("preferred_paths", {}).items():
                if rid not in participants:
                    paths.setdefault(rid, []).append(list(route))
            for step in resolution.get("steps", ())[resolution.get("index", 0):]:
                rid = step["robot_id"]
                if rid not in participants:
                    paths.setdefault(rid, []).append(list(step["path"]))
        return paths

    def _parallel_plan_is_current(self, plan, pending):
        """Reject newly occupied corridors without invalidating normal progress.

        Traversing an unchanged external route only shrinks its reservation;
        that must not starve an independent slow planner. New routes from
        other committed groups are checked before this result is installed.
        The ordinary executor collision checks remain authoritative.
        """
        baseline = pending.get("external_paths", {})
        current = self._parallel_protected_paths(pending["participants"])
        routes = list(plan.get("preferred_paths", {}).values())
        routes.extend(step["path"] for step in plan.get("relocations", ()))
        for rid, protected in current.items():
            def corridor(paths):
                cells = set()
                for path in paths:
                    cells.update(swept_robot_corridor(
                        path, self.world.robot_radius, self.world.robot_radius,
                        self.world.grid_size))
                return cells
            newly_reserved = corridor(protected) - corridor(baseline.get(rid, ()))
            if newly_reserved and any(
                    not _route_exits_without_reentry(route, newly_reserved)
                    for route in routes if route):
                return False
        return True

    def _restore_pending_phases(self, pending):
        for robot_id, original_phase in pending["original_phases"].items():
            robot = self._robot(robot_id)
            if robot.phase == "waiting" and robot.waiting_for == "conflict-planner":
                robot.phase = original_phase
                robot.waiting_for = None

    def _poll_conflict_plans(self):
        """Commit completed planner results on the simulation thread only."""
        pending_plans = getattr(self, "pending_conflict_plans", None)
        if not pending_plans:
            return
        completed_ids = sorted(
            planning_id
            for planning_id, pending in pending_plans.items()
            if pending["future"].done()
        )
        for planning_id in completed_ids:
            pending = pending_plans.pop(planning_id)
            if pending["generation"] != self._planning_generation:
                continue
            stale = any(
                self._planning_signature(self._robot(robot_id)) != signature
                for robot_id, signature in pending["signatures"].items()
            )
            if stale:
                self._restore_pending_phases(pending)
                print(f"P{planning_id} discarded because its snapshot is stale")
                continue
            try:
                plan = pending["future"].result()
            except RuntimeError as error:
                self._restore_pending_phases(pending)
                if any(self._robot(rid).phase == "acting" and
                       self._robot(rid).action_remaining > 0
                       for rid in pending["participants"]):
                    continue
                self._record_failed_conflict(
                    [self._robot(rid) for rid in pending["participants"]], error)
                if self._hold_unresolved(pending["participants"]):
                    continue
                raise RuntimeError(
                    "Active-agent conflict has no feasible direct reroute or "
                    "BnB relocation resolution"
                ) from error
            if plan is None:
                self._restore_pending_phases(pending)
                continue
            self.planning_wall_time_s += plan.get("search_stats", {}).get("planning_wall_time_s", 0.0)
            if not self._parallel_plan_is_current(plan, pending):
                self._restore_pending_phases(pending)
                print(f"P{planning_id} discarded because another group's corridor changed")
                continue
            if not self._enabled_robots_unchanged(plan):
                self._restore_pending_phases(pending)
                print(f"P{planning_id} discarded because an enabling robot changed")
                continue
            self._record_conflict(plan, pending["participants"])
            print(f"P{planning_id} finished; committing on simulation thread")
            # Reconstruct the live pre-planning phases before installing the
            # selected local barrier.  This lets reroute execution record and
            # later restore the held active workers exactly.
            self._restore_pending_phases(pending)
            if plan.get("strategy") == "short_replan":
                self._begin_reroute_plan(plan, pending["participants"])
            else:
                self._begin_resolution_plan(plan, pending["participants"])

    def _choose_service_wait_or_reroute(self, cluster):
        """Optimize a finite candidate set at service-state decision events."""
        signature = tuple(
            (r.robot_id, r.cell, r.phase,
             None if r.current_task is None else r.current_task["id"], r.goal,
             tuple(self._remaining_path(r)))
            for r in self.robots
        )
        cache = getattr(self, "_service_choice_cache", None)
        if cache is None:
            cache = self._service_choice_cache = {}
        key = tuple(sorted(r.robot_id for r in cluster))
        if cache.get(key) == signature:
            return
        cache[key] = signature
        acting = [r for r in cluster if r.phase == "acting"]
        workers = [
            r for r in cluster
            if r.phase in {"moving", "preview"} and r.goal is not None
        ]
        if not workers:
            return
        # Only the currently executing non-preemptive action is visible to
        # the local intervention model. Never inspect downstream task chains.
        hold = max(r.action_remaining for r in acting)
        clearance = 2 * self.world.robot_radius / self.world.grid_size
        candidates = []

        def evaluate(strategy, worker=None, route=None):
            delays = {r.robot_id: hold for r in workers if r is not worker}
            paths = {} if worker is None else {worker.robot_id: list(route)}
            extra = 0.0 if worker is None else max(0.0,
                path_length(route, self.world.grid_size)
                - path_length(self._remaining_path(worker), self.world.grid_size))
            candidates.append(dict(
                strategy=strategy,
                estimated_makespan=math.nan,
                total_distance=extra,
                additional_distance=extra,
                total_delay=0.0,
                local_resolution_distance=extra,
                local_resolution_delay=max(delays.values(), default=0.0),
                delay_by_robot=delays,
                preferred_paths=paths, planned_paths=paths,
                relocations=[], rerouted_agents=[] if worker is None else [worker.robot_id],
                selected_hypothesis="H(service completion)" if worker is None
                    else f"H({worker.robot_id} reroute during service)",
                priority_robot=None if worker is None else worker.robot_id,
            ))

        evaluate("wait")
        for worker in workers:
            others = [r for r in self.robots if r.robot_id != worker.robot_id]
            routes = dynamic_replan_candidates(
                self.world.navigation_cells, worker.cell, worker.goal,
                stationary_robot_centres=[r.cell for r in others],
                clearance_cells=clearance, robot_speed=self.steps_per_second,
                candidate_count=3,
            )
            for route in routes:
                if _route_clears_protected_corridors(
                    route, {r.robot_id: self._remaining_path(r) for r in others},
                    self.world.robot_radius, self.world.grid_size,
                ):
                    evaluate("service_reroute", worker, route)
        # Non-preemptive service is a feasibility constraint, not a priority rule.
        # The same selector compares all scored candidates and relocation leaves.
        resolve = lambda priority_ids, extra: mdgs_resolve(
            robots=cluster, dag_robots=self.robots,
            priority_robot_ids=priority_ids,
            participant_ids=key, tasks=self.tasks, task_status=self.task_status,
            objects=self.objects, navigation_cells=self.world.navigation_cells,
            robot_radius=self.world.robot_radius, grid_size=self.world.grid_size,
            speed_cells_per_second=self.steps_per_second,
            additional_candidates=extra,
            fixed_robot_ids=[r.robot_id for r in acting],
            allow_composed_clearance=getattr(self, "allow_composed_clearance", True),
            external_protected_paths={
                r.robot_id: self._remaining_path(r)
                for r in self.robots if r.robot_id not in key
            },
            # A forecast wait cost is not a certified feasible upper bound for
            # a complete collision-free mission: never use it for BnB pruning.
            selection_policy=getattr(self, "selection_policy", "marco"),
            planning_timeout_s=getattr(self, "planning_timeout_s", None),
            local_time_evaluator=lambda candidate: _local_resolution_time(
                candidate, self.robots, set(key), self.world.navigation_cells,
                self.world.robot_radius, self.world.grid_size, self.steps_per_second, self.objects),
            diagnostics=getattr(self, "_service_search_diagnostics", None),
            preserve_priority_corridor=getattr(self,"preserve_priority_corridor",True),
            dag_candidate_refiner=(
                _make_release_refiner(self.robots,self.tasks,self.task_status,
                    self.objects,self.world.navigation_cells,self.world.robot_radius,self.world.grid_size,
                    self.steps_per_second,set(key),getattr(self,"release_prediction_model","dynamic_events_guarded"),
                    getattr(self,"anticipated_delay_horizon",5.),
                    hypothesis_workers=getattr(self,"hypothesis_workers",1)) if self.selection_policy=="marco"
                    and getattr(self,"use_release_prediction",True)
                    and not getattr(self,"_release_prediction_disabled",False)
                    and getattr(self,"preserve_priority_corridor",True)
                    else None
            ),
            use_dag_priority=getattr(self, "use_dag_priority", True),
            incremental_dag_evaluation=getattr(
                self, "incremental_dag_evaluation", True
            ),
        )
        plan = resolve_with_grant(resolve, tuple(r.robot_id for r in workers),
                                  candidates, self._grant_holder(key))
        self._record_conflict(plan, key)
        stats = plan["search_stats"]
        audit = dict(
            participants=key, selected=plan["candidate_id"],
            strategy=plan["strategy"], service_hold_forecast_s=hold,
            fixed_service_robots=[r.robot_id for r in acting],
            optimality_scope="minimum predicted objective among evaluated candidates",
            wait_model="service completion forecast; subsequent conflicts reoptimized",
            search_stats=deepcopy(stats),
        )
        if not hasattr(self, "service_decision_history"):
            self.service_decision_history = []
        self.service_decision_history.append(audit)
        for candidate in stats["candidate_evaluations"]:
            print(
                f"Service candidate {candidate['candidate_id']}: "
                f"{candidate['strategy']} DAG={candidate['estimated_makespan']:.3f}s, "
                f"extra={candidate['additional_distance']:.3f}m, "
                f"delay={candidate['total_delay']:.3f}s"
            )
        print(f"Service optimize selected {plan['candidate_id']}")
        if plan["strategy"] == "service_reroute":
            worker = self._robot(plan["rerouted_agents"][0])
            worker.path = list(plan["preferred_paths"][worker.robot_id])
            worker.path_index = 0
            worker.movement_credit = 0.0
            worker.movement_edge = None
            worker.waiting_for = None
            worker.phase = "moving"
            self.task_status[worker.current_task["id"]] = "running"
        elif plan["strategy"] == "relocate":
            resolution_id = self._begin_resolution_plan(plan, set(key))
            if resolution_id in self.active_resolutions:
                self.active_resolutions[resolution_id]["fixed_service_robots"] = {
                    r.robot_id for r in acting
                }

    def _resolve_contact_clusters(self, clusters):
        """Start independent bounded local repairs; merge interacting plans."""
        activated = False
        for detected_cluster in clusters:
            cluster_ids = {robot.robot_id for robot in detected_cluster}
            pending_overlaps = self._overlapping_pending_plan_ids(cluster_ids)
            if pending_overlaps:
                existing_participants = set().union(
                    *(
                        self.pending_conflict_plans[value]["participants"]
                        for value in pending_overlaps
                    )
                )
                if (
                    len(pending_overlaps) == 1
                    and cluster_ids <= existing_participants
                ):
                    continue
                cluster_ids.update(
                    self._cancel_pending_plans(pending_overlaps)
                )
            overlaps = self._overlapping_resolution_ids(cluster_ids)
            if overlaps:
                existing_participants = set().union(
                    *(
                        self.active_resolutions[value]["participants"]
                        for value in overlaps
                    )
                )
                if len(overlaps) == 1 and cluster_ids <= existing_participants:
                    resolution = self.active_resolutions[overlaps[0]]
                    if resolution.get("kind") == "relocation":
                        # Expected contact while the selected mover is still
                        # executing the committed separation path.  Once that
                        # path has ended, the resolution becomes yield_wait;
                        # a later contact then represents a new horizon and
                        # must be optimized again instead of being suppressed
                        # forever by the old participant reservation.
                        continue
                cluster_ids.update(self._cancel_resolutions(overlaps))
            cluster = [self._robot(robot_id) for robot_id in sorted(cluster_ids)]
            if self._holding_unresolved(cluster_ids):
                continue
            if self.selection_policy == "reroute_only":
                plan = self._plan_snapshot(cluster)
                if plan is None:
                    raise RuntimeError("baseline_no_feasible_intervention")
                self._record_conflict(plan, cluster_ids)
                # Direct A* only: do not install a yielding/holding barrier.
                worker = self._robot(plan["rerouted_agents"][0])
                worker.path = list(plan["preferred_paths"][worker.robot_id])
                worker.path_index = 0
                worker.movement_credit = 0.0
                worker.movement_edge = None
                worker.phase = "moving"
                activated = True
                continue
            if any(
                robot.phase == "acting" and robot.action_remaining > 0
                for robot in cluster
            ):
                started = time.perf_counter()
                self._service_search_diagnostics = {}
                try:
                    self._choose_service_wait_or_reroute(cluster)
                except (RuntimeError, TimeoutError) as error:
                    error.stats = {**self._service_search_diagnostics, **getattr(error, "stats", {}),
                                   "planning_wall_time_s": time.perf_counter() - started}
                    self._record_failed_conflict(cluster, error)
                    if not self._hold_unresolved(cluster_ids):
                        raise
                finally:
                    self.planning_wall_time_s += time.perf_counter() - started
                # A selected reroute replaces the next edge in this same tick.
                activated = True
                continue
            workers = [
                robot
                for robot in cluster
                if robot.current_task is not None
                and robot.phase in {"preview", "moving", "waiting"}
            ]
            if not workers:
                continue
            if not getattr(self, "async_conflict_planning", False):
                try:
                    plan = self._plan_snapshot(cluster)
                except (RuntimeError, TimeoutError):
                    if self._hold_unresolved(cluster_ids):
                        continue
                    raise
                self._record_conflict(plan, cluster_ids)
                if plan["strategy"] == "short_replan":
                    self._begin_reroute_plan(plan, cluster_ids)
                else:
                    self._begin_resolution_plan(plan, cluster_ids)
                activated = True
                continue
            self._submit_conflict_plan(cluster)
            activated = True
        return activated

    def _team_signature(self):
        return tuple(
            (r.robot_id, r.cell, r.phase,
             None if r.current_task is None else r.current_task["id"], r.goal)
            for r in self.robots
        )

    def _hold_unresolved(self, robot_ids):
        """Report an unresolved conflict and hold its robots under the guard.

        MDGS gives no liveness guarantee: when the bounded search yields no
        realizable branch, the robots keep their positions (the per-step
        guard rejects every unsafe motion) and the conflict is searched again
        only after the team state changes. Baselines defined to fail keep
        raising.
        """
        if self.selection_policy == "reroute_only":
            return False
        key = tuple(sorted(robot_ids))
        self.grant_stats["unresolved_holds"] += 1
        self._unresolved_conflicts[key] = self._team_signature()
        print(f"Unresolved conflict for {', '.join(key)}; holding under the guard")
        return True

    def _holding_unresolved(self, robot_ids):
        key = tuple(sorted(robot_ids))
        held = getattr(self, "_unresolved_conflicts", {})
        if key not in held:
            return False
        if held[key] == self._team_signature():
            return True
        del held[key]
        return False

    def _plan_snapshot(self, cluster):
        started = time.perf_counter()
        diagnostics = {}
        try:
            return _compute_conflict_plan(
                cluster=cluster, dag_robots=self.robots, tasks=self.tasks,
                task_status=self.task_status, objects=self.objects,
                navigation_cells=self.world.navigation_cells,
                robot_radius=self.world.robot_radius, grid_size=self.world.grid_size,
                speed_cells_per_second=self.steps_per_second,
                selection_policy=self.selection_policy,
                planning_timeout_s=getattr(self, "planning_timeout_s", None),
                diagnostics=diagnostics,
                use_dag_priority=getattr(self, "use_dag_priority", True),
                incremental_dag_evaluation=getattr(
                    self, "incremental_dag_evaluation", True
                ),

                anticipated_delay_horizon=getattr(self, "anticipated_delay_horizon", 5.),
                preserve_priority_corridor=getattr(self, "preserve_priority_corridor", True),
                use_release_prediction=(getattr(self, "use_release_prediction", True)
                                        and not getattr(self,"_release_prediction_disabled",False)),
                release_prediction_model=getattr(self, "release_prediction_model", "dynamic_events_guarded"),
                hypothesis_workers=getattr(self, "hypothesis_workers", 1),
                allow_composed_clearance=getattr(self, "allow_composed_clearance", True),
                non_enabling_robot_ids=self._reserved_robot_ids(),
                forced_priority_id=self._grant_holder(robot.robot_id for robot in cluster),
            )
        except (RuntimeError, TimeoutError) as error:
            error.stats = {**diagnostics, **getattr(error, "stats", {}),
                           "planning_wall_time_s": time.perf_counter() - started}
            self._record_failed_conflict(cluster, error)
            raise
        finally:
            self.planning_wall_time_s += time.perf_counter() - started

    def _record_failed_conflict(self, cluster, error):
        self.conflict_events.append(dict(
            conflict_id=len(self.conflict_events) + 1,
            simulation_time_s=getattr(self, "simulation_time_s", 0.0),
            policy=self.selection_policy,
            participants=sorted(r.robot_id for r in cluster),
            selected_candidate=None, strategy="failure", relocations=0,
            failure_reason=str(error), search_stats=deepcopy(getattr(error, "stats", {})),
        ))

    def _oldest_grant(self, robot_ids):
        holders = [r for r in robot_ids if r in getattr(self, "grants", {})]
        return min(holders, key=self.grants.get) if holders else None

    def _grant_holder(self, robot_ids):
        """Grant holder of R_c whose priority must be enforced, or None.

        The oldest grant may be overtaken at most ``grant_preemption_limit``
        times before its holder starts its action (bounded waiting); after
        that only its hypothesis is searched.
        """
        holder = self._oldest_grant(robot_ids)
        if holder is None or self.grant_preemptions.get(holder, 0) < self.grant_preemption_limit:
            return None
        return holder

    def _update_grants(self, plan, participants):
        """Count overtakings of the oldest grant; the new priority robot keeps
        the first grant it received."""
        if not getattr(self, "use_grants", False):
            return
        if plan.get("grant_forced"):
            self.grant_stats["forced"] += 1
        if plan.get("grant_override"):
            self.grant_stats["overrides"] += 1
        robot_id = plan.get("priority_robot")
        holder = self._oldest_grant(participants)
        if holder is not None and robot_id not in (None, holder):
            self.grant_preemptions[holder] = self.grant_preemptions.get(holder, 0) + 1
            self.grant_stats["preemptions"] += 1
        if robot_id is None or self._robot(robot_id).current_task is None:
            return
        if robot_id not in self.grants:
            self.grant_stats["granted"] += 1
            self.grants[robot_id] = (self.simulation_time_s, robot_id)

    def _record_conflict(self, plan, participants):
        self._update_grants(plan, participants)
        if plan.get("search_stats",{}).get("release_prediction",{}).get("status")=="fallback":
            self._release_prediction_disabled=True
        self.conflict_events.append(dict(
            conflict_id=len(self.conflict_events) + 1,
            simulation_time_s=getattr(self, "simulation_time_s", 0.0),
            policy=self.selection_policy, participants=sorted(participants),
            selected_candidate=plan.get("candidate_id"),
            strategy=plan["strategy"],
            relocations=len(plan.get("relocations", ())),
            search_stats=deepcopy(plan.get("search_stats", {})),
        ))

    def _enabled_robots_unchanged(self, plan):
        """An enabling robot joined R_c from its snapshot pose; recheck it."""
        starts = {step["robot_id"]: step["start"] for step in plan.get("relocations", ())}
        reserved = self._reserved_robot_ids()
        for robot_id in plan.get("enabled_robots", ()):
            robot = self._robot(robot_id)
            if (robot_id in reserved or robot.phase != "idle"
                    or robot.current_task is not None
                    or tuple(robot.cell) != tuple(starts.get(robot_id, robot.cell))):
                return False
        return True

    def _begin_resolution_plan(self, plan, participant_ids):
        """Freeze affected workers and start an ordered relocation plan."""
        steps = list(plan["relocations"])
        # A re-orientation branch has no steps: it goes straight to the
        # yield-wait phase, in which R_h passes first.
        if not steps and not plan.get("held_agents"):
            return None
        # Enabling robots that joined R_c (18) are held by the same barrier.
        participants = set(participant_ids) | set(plan.get("enabled_robots", ()))
        if self._overlapping_resolution_ids(participants):
            raise RuntimeError("A robot cannot belong to two active resolutions")
        resolution_id = self._next_resolution_id
        self._next_resolution_id += 1
        self.active_resolutions[resolution_id] = {
            "kind": "relocation",
            "steps": steps,
            "index": 0,
            "preferred_paths": plan["preferred_paths"],
            "participants": participants,
            "priority_robot": plan.get("priority_robot"),
            # A joint candidate first moves the priority robot to create
            # space for a boxed-in blocker.  Its planned continuation is
            # valid only after every ordered staging step has completed, so
            # the ordinary one-sided look-ahead release is not applicable.
            "joint_staging": any(
                step["robot_id"] == plan.get("priority_robot")
                for step in steps
            ),
            "original_goals": {
                robot_id: self._robot(robot_id).goal
                for robot_id in participants
            },
        }
        if not hasattr(self, "resolution_history"):
            self.resolution_history = []
        self.resolution_history.append(
            {
                "resolution_id": resolution_id,
                "strategy": plan.get("strategy", "relocate"),
                "intervention_type": plan.get("strategy", "relocate"),
                "selected_candidate": plan.get("candidate_id"),
                "selected_hypothesis": plan["selected_hypothesis"],
                "estimated_makespan": plan["estimated_makespan"],
                "total_distance": plan["total_distance"],
                "additional_distance": plan.get(
                    "additional_distance",
                    plan["total_distance"],
                ),
                "total_delay": plan["total_delay"],
                "local_resolution_delay": plan.get(
                    "local_resolution_delay", 0.0
                ),
                "local_resolution_distance": plan.get(
                    "local_resolution_distance",
                    plan["total_distance"],
                ),
                "search_stats": plan["search_stats"],
            }
        )
        for robot_id in participants:
            robot = self._robot(robot_id)
            if robot.current_task is not None and robot.phase != "acting":
                robot.phase = "waiting"
                robot.waiting_for = None
        stats = plan["search_stats"]
        sequence = " -> ".join(
            f"{step['robot_id']}@{list(step['destination'])}" for step in steps
        )
        print(
            f"C{resolution_id} BnB resolution: "
            f"roots={stats['roots']}, expanded={stats['expanded']}, "
            f"bound-pruned={stats['bound_pruned']}, "
            f"feasible={stats['feasible']}"
        )
        self._print_resolution_candidates(resolution_id, plan)
        print(
            f"optimize -> makespan={plan['estimated_makespan']:.2f}s, "
            f"distance={plan['total_distance']:.2f}m, "
            "extra="
            f"{plan.get('additional_distance', plan['total_distance']):.2f}m, "
            f"delay={plan['total_delay']:.2f}s"
        )
        print(f"C{resolution_id} selected: {plan['selected_hypothesis']}")
        print(f"C{resolution_id} relocation plan: {sequence}")
        self._start_next_resolution_step(resolution_id)
        return resolution_id

    def _start_next_resolution_step(self, resolution_id):
        resolution = self.active_resolutions.get(resolution_id)
        if resolution is None:
            return
        index = resolution["index"]
        if index >= len(resolution["steps"]):
            self._finish_resolution_plan(resolution_id)
            return
        step = resolution["steps"][index]
        mover = self._robot(step["robot_id"])
        route = list(step["path"])
        if route[0] != mover.cell:
            raise RuntimeError(
                f"Resolution path for {mover.robot_id} starts at stale position"
            )
        mover.path = route
        mover.path_index = 0
        mover.goal = route[-1]
        if mover.phase == "acting":
            mover.interrupted_action_remaining = mover.action_remaining
        mover.phase = "parking"
        print(
            f"C{resolution_id} relocation "
            f"{index + 1}/{len(resolution['steps'])}: "
            f"{mover.robot_id} follows {len(route)} A* cells to "
            f"{list(mover.goal)}"
        )

    def _complete_resolution_step(self, resolution_id, mover):
        resolution = self.active_resolutions[resolution_id]
        mover.path = [mover.cell]
        mover.path_index = 0
        mover.goal = None
        mover.phase = "waiting" if mover.current_task is not None else "idle"
        mover.waiting_for = None
        resolution["index"] += 1
        self._start_next_resolution_step(resolution_id)

    def _parking_resolution_ids(self, robot_id):
        """Return resolutions whose live relocation step belongs to a robot.

        Completed relocation plans can remain active as ``yield_wait``
        reservations.  Their index is intentionally one past the final step,
        so they must not be treated as if they still had a current mover.
        """
        matches = []
        for resolution_id, resolution in self.active_resolutions.items():
            steps = resolution.get("steps", ())
            index = resolution.get("index", 0)
            if (
                0 <= index < len(steps)
                and steps[index].get("robot_id") == robot_id
            ):
                matches.append(resolution_id)
        return matches

    def _recover_orphaned_parking(self, robot):
        """Restore a mover whose resolution was cancelled on its arrival tick."""
        robot.path = [robot.cell]
        robot.path_index = 0
        robot.goal = None
        robot.waiting_for = None
        if robot.current_task is None:
            robot.phase = "idle"
        else:
            destination = self.objects[
                self._destination_name(robot.current_task)
            ]
            route = preferred_path_to_object(
                self.world.navigation_cells,
                robot.cell,
                destination["cells"],
                interaction_cells=destination.get("interaction_cells"),
                robot_speed=self.steps_per_second,
                candidate_count=3,
            )
            if route is None:
                raise RuntimeError(
                    "Cannot restore task path after cancelled parking motion "
                    f"for {robot.robot_id}"
                )
            robot.path = list(route)
            robot.path_index = 0
            robot.goal = route[-1]
            robot.phase = "moving"
            self.task_status[robot.current_task["id"]] = "running"
        print(
            f"Recovered {robot.robot_id} at the endpoint of a cancelled "
            "parking motion"
        )

    def _finish_resolution_plan(self, resolution_id):
        resolution = self.active_resolutions[resolution_id]
        paths = resolution["preferred_paths"]
        priority_robot = resolution.get("priority_robot")
        for robot_id, planned_path in paths.items():
            if priority_robot is not None and robot_id != priority_robot:
                continue
            if (
                robot_id == priority_robot
                and resolution.get("priority_released_early")
            ):
                # Look-ahead already installed this route and the robot may
                # have advanced well beyond its original path start.
                continue
            robot = self._robot(robot_id)
            if robot.current_task is None or robot.phase == "acting":
                continue
            route = list(planned_path)
            if not route or route[0] != robot.cell:
                raise RuntimeError(
                    f"Final preferred path for {robot_id} has a stale start"
                )
            robot.path = route
            robot.path_index = 0
            robot.goal = route[-1]
            robot.waiting_for = None
            robot.phase = "moving"
            self.task_status[robot.current_task["id"]] = "running"
            if len(route) == 1:
                self._begin_action(robot)
        if priority_robot is not None:
            # Every yielder has reached its clearance pose. Generate a fresh
            # continuation from that actual pose to its live task goal; this
            # is the path corridor used by the release reservation below.
            for robot_id in resolution["participants"] - {priority_robot}:
                robot = self._robot(robot_id)
                if robot.current_task is None or robot.phase == "acting":
                    continue
                destination = self.objects[
                    self._destination_name(robot.current_task)
                ]
                continuation = preferred_path_to_object(
                    self.world.navigation_cells,
                    robot.cell,
                    destination["cells"],
                    interaction_cells=destination.get("interaction_cells"),
                    robot_speed=self.steps_per_second,
                    candidate_count=3,
                )
                if continuation is None:
                    raise RuntimeError(
                        f"No continuation from clearance pose for {robot_id}"
                    )
                paths[robot_id] = list(continuation)
            resolution["kind"] = "yield_wait"
            print(
                f"C{resolution_id} released {priority_robot}; yielding robots "
                "resume when their new path corridors are body-clear"
            )
            self._release_completed_priority_yields()
            return
        self.active_resolutions.pop(resolution_id)
        for robot_id in resolution["participants"]:
            robot = self._robot(robot_id)
            if robot.current_task is None and robot.phase == "waiting":
                robot.phase = "idle"
        print(
            f"C{resolution_id} complete; conflict-free preferred paths released"
        )
        self._start_ready_tasks()

    @staticmethod
    def _distance_limited_path(path, distance_limit):
        """Return a discrete route prefix spanning at least distance_limit."""
        return distance_prefix(list(path), distance_limit)

    def _release_priority_by_lookahead(self):
        """Release a priority robot while its yielder is still relocating.

        The resolution remains active, so the same contact cannot generate a
        second hypothesis. Release requires body separation plus a timed,
        swept-motion-safe horizon for the priority route and the active
        relocation route. Stationary participants must also be outside that
        look-ahead corridor.
        """
        clearance_cells = (
            2.0 * self.world.robot_radius / self.world.grid_size
        )
        lookahead_cells = max(
            2.0 * clearance_cells,
            self.steps_per_second,
        )
        for resolution_id, resolution in self.active_resolutions.items():
            if (
                resolution.get("kind") != "relocation"
                or resolution.get("priority_released_early")
                or resolution.get("joint_staging")
            ):
                continue
            priority_id = resolution.get("priority_robot")
            if priority_id is None:
                continue
            index = resolution["index"]
            if index >= len(resolution["steps"]):
                continue
            mover_id = resolution["steps"][index]["robot_id"]
            if mover_id == priority_id:
                continue
            mover = self._robot(mover_id)
            priority = self._robot(priority_id)
            if (
                mover.phase != "parking"
                or priority.current_task is None
                or priority.phase == "acting"
            ):
                continue
            separation = math.dist(mover.cell, priority.cell)
            if separation <= clearance_cells + 1e-9:
                continue

            priority_route = list(
                resolution["preferred_paths"].get(priority_id, ())
            )
            if not priority_route or priority_route[0] != priority.cell:
                continue
            mover_route = self._remaining_path(mover)
            if not priority_motion_is_clear(
                priority_route, mover_route,
                [self._robot(robot_id).cell for robot_id in resolution['participants']
                 if robot_id not in {priority_id, mover_id}],
                clearance_cells, self.steps_per_second):
                continue

            priority.path = priority_route
            priority.path_index = 0
            priority.goal = priority_route[-1]
            priority.waiting_for = None
            priority.phase = "moving"
            self.task_status[priority.current_task["id"]] = "running"
            resolution["priority_released_early"] = True
            resolution["lookahead_cells"] = lookahead_cells
            print(
                f"C{resolution_id} look-ahead released {priority_id} while "
                f"{mover_id} is still relocating: separation="
                f"{separation:.2f} cells, horizon={lookahead_cells:.2f} cells"
            )
            if len(priority_route) == 1:
                self._begin_action(priority)

    def _release_completed_priority_yields(self):
        """Replan and resume parked yielders from the observed live state.

        Candidate generation happens only at real/predicted contact. After a
        relocation, release one yielder at a time using dynamic A* around the
        robot bodies that actually remain.  Removing a released robot from the
        reservation lets it execute normally while later yielders stay parked.
        This is the receding-horizon half of park-pass-resume: a route that was
        blocked in the original snapshot is not treated as permanently
        impossible, and a stale static continuation is never forced through a
        robot that stopped at its goal.
        """
        clearance_cells = (
            2.0 * self.world.robot_radius / self.world.grid_size
        )
        def cached_route(key, compute):
            # Scoped to one immutable counterfactual batch, never the live
            # world. Cache every geometric input, including moved objects.
            cache=getattr(self,"_release_prediction_route_cache",None)
            if cache is None:
                return compute()
            if key not in cache:
                route=compute()
                cache[key]=None if route is None else tuple(route)
            return None if cache[key] is None else list(cache[key])
        completed = []
        for resolution_id, resolution in self.active_resolutions.items():
            if resolution.get("kind") != "yield_wait":
                continue
            priority_id = resolution["priority_robot"]
            priority = self._robot(priority_id)
            yielding_ids = sorted(
                resolution["participants"] - {priority_id}
            )
            separated = all(
                math.dist(priority.cell, self._robot(robot_id).cell)
                > clearance_cells
                for robot_id in yielding_ids
            )
            if priority.phase == "parking" or not separated:
                continue

            released = False
            for robot_id in yielding_ids:
                robot = self._robot(robot_id)
                if robot.current_task is None:
                    resolution["participants"].discard(robot_id)
                    continue
                if robot.phase == "acting":
                    resolution["participants"].discard(robot_id)
                    continue

                destination = self.objects[
                    self._destination_name(robot.current_task)
                ]
                original_goal = resolution.get("original_goals", {}).get(
                    robot_id
                )
                other_centres = tuple(
                    other.cell
                    for other in self.robots
                    if other.robot_id != robot_id
                )
                route, nominal, _ = choose_continuation_route(
                    self.world.navigation_cells, robot.cell, destination,
                    original_goal, other_centres, clearance_cells,
                    self.steps_per_second, cached_route)
                if route is None:
                    continue
                if nominal is not None and priority.current_task is not None:
                    priority_remaining = self._remaining_path(priority)
                    priority_travel = path_length(
                        priority_remaining
                    ) / self.steps_per_second
                    priority_service = (
                        priority.action_remaining
                        if priority.phase == "acting"
                        else float(priority.current_task.get("duration", 0.0))
                    )
                    reroute_now = path_length(route) / self.steps_per_second
                    wait_then_nominal = (
                        priority_travel
                        + priority_service
                        + path_length(nominal) / self.steps_per_second
                    )
                    if wait_for_nominal_is_better(
                        priority_remaining, priority_service, nominal, route,
                        robot.cell, clearance_cells, self.steps_per_second):
                        decision_key = f"wait-{robot_id}"
                        if decision_key not in resolution:
                            resolution[decision_key] = True
                            print(
                                f"C{resolution_id} continuation optimize keeps "
                                f"{robot_id} parked: wait+nominal="
                                f"{wait_then_nominal:.2f}s < reroute-now="
                                f"{reroute_now:.2f}s"
                            )
                        continue
                elif (
                    nominal is not None
                    and priority.current_task is None
                    and _path_conflict(
                        nominal,
                        [priority.cell],
                        clearance_cells,
                    )
                ):
                    # The former priority is now an idle blocker. Follow the
                    # shorter guarded nominal route until the swept detector
                    # opens a new optimization in which that idle robot can be
                    # relocated, instead of committing to a global detour.
                    route = nominal
                if self._is_navigating(priority):
                    if not continuation_motion_is_clear(
                        self._remaining_path(priority), route,
                        clearance_cells, self.steps_per_second):
                        # Keep the holding pose until the two observed motion
                        # prefixes admit a swept-safe simultaneous release.
                        continue
                resolution["preferred_paths"][robot_id] = list(route)
                robot.path = route
                robot.path_index = 0
                robot.goal = route[-1]
                robot.waiting_for = None
                robot.phase = "moving"
                self.task_status[robot.current_task["id"]] = "running"
                resolution["participants"].discard(robot_id)
                released = True
                print(
                    f"C{resolution_id} replanned and released {robot_id} "
                    f"from its holding pose ({len(route)} A* cells)"
                )
                if len(route) == 1:
                    self._begin_action(robot)
                # Keep the other yielders parked. Their paths are regenerated
                # from the next observed state instead of being committed as
                # simultaneous static corridors.
                break

            if resolution["participants"] <= {priority_id}:
                completed.append(resolution_id)
            elif not released and not resolution.get("path_hold_reported"):
                resolution["path_hold_reported"] = True
                print(
                    f"C{resolution_id} bodies clear; no body-safe yielder "
                    "continuation yet, keeping the holding reservation"
                )
        for resolution_id in completed:
            self.active_resolutions.pop(resolution_id)
            print(
                f"C{resolution_id} complete; parked continuations released"
            )
        if completed:
            self._start_ready_tasks()

    def _begin_action(self, robot):
        task = robot.current_task
        getattr(self, "grants", {}).pop(robot.robot_id, None)
        getattr(self, "grant_preemptions", {}).pop(robot.robot_id, None)
        robot.phase = "acting"
        robot.action_remaining = (
            robot.interrupted_action_remaining
            if robot.interrupted_action_remaining is not None
            else float(task["duration"])
        )
        robot.interrupted_action_remaining = None
        self.task_status[task["id"]] = "acting"
        print(
            f"{robot.robot_id} begins {task['action']} for "
            f"{task['duration']:.1f}s"
        )

    def _finish_action(self, robot):
        task = robot.current_task
        action = task["action"]
        object_name = task["object"]
        if action == "pick":
            if robot.carrying is not None:
                raise RuntimeError(f"{robot.robot_id} is already carrying an object")
            self.objects[object_name]["visible"] = False
            for contained in self.objects.values():
                if contained.get("contained_by") == object_name:
                    contained["visible"] = False
            robot.carrying = object_name
        elif action == "place":
            if robot.carrying != object_name:
                raise RuntimeError(
                    f"{robot.robot_id} cannot place {object_name}; "
                    f"it carries {robot.carrying}"
                )
            target = self.objects[task["target"]]
            moved = self.objects[object_name]
            moved["cell"] = target["cell"]
            moved["cells"] = frozenset({target["cell"]})
            moved["visible"] = True
            moved["contained_by"] = task["target"]
            for contained in self.objects.values():
                if contained.get("contained_by") == object_name:
                    contained["cell"] = target["cell"]
                    contained["cells"] = frozenset({target["cell"]})
                    contained["visible"] = True
            robot.carrying = None
        elif action == "open":
            self.objects[object_name]["is_open"] = True
        elif action == "close":
            self.objects[object_name]["is_open"] = False
        elif action == "toggle_on":
            self.objects[object_name]["is_on"] = True
        elif action == "toggle_off":
            self.objects[object_name]["is_on"] = False
        elif action == "wash":
            self.objects[object_name]["washed"] = True

        self.task_status[task["id"]] = "completed"
        print(
            f"Completed T{task['id']}: {robot.robot_id} "
            f"{action} {object_name}"
        )
        robot.phase = "idle"
        robot.current_task = None
        robot.action_remaining = 0.0
        robot.goal = None
        robot.path = [robot.cell]
        robot.path_index = 0
        self._start_ready_tasks()

    def _update_actions(self, elapsed, eligible_actions=None):
        reserved = self._reserved_robot_ids()
        newly_acting = set()
        for robot in self.robots:
            if robot.phase != "preview":
                continue
            robot.preview_remaining = max(
                0.0,
                robot.preview_remaining - elapsed,
            )
            if robot.preview_remaining > 0.0:
                continue
            robot.phase = "moving"
            self.task_status[robot.current_task["id"]] = "running"
            print(
                f"Started T{robot.current_task['id']}: {robot.robot_id} "
                f"{robot.current_task['action']} "
                f"{robot.current_task['object']}"
            )
            if len(robot.path) == 1:
                self._begin_action(robot)
                newly_acting.add(robot.robot_id)

        completed = []
        for robot in self.robots:
            if (
                robot.phase != "acting"
                or robot.robot_id in newly_acting
                or robot.robot_id in reserved
                or eligible_actions is not None and robot.robot_id not in eligible_actions
            ):
                continue
            robot.action_remaining = max(0.0, robot.action_remaining - elapsed)
            if robot.action_remaining == 0.0:
                completed.append(robot)
        for robot in completed:
            self._finish_action(robot)

    @staticmethod
    def _is_navigating(robot):
        return robot.phase in {"moving", "parking"}

    def next_event_duration(self):
        """Seconds until the next action/metric edge completion, capped for UI."""
        self._update_actions(0.0)
        durations = [1.0 / self.steps_per_second]
        for robot in self.robots:
            if self._is_navigating(robot):
                target = robot.path[min(robot.path_index + 1, len(robot.path)-1)]
                edge = (robot.cell, target)
                credit = robot.movement_credit if robot.movement_edge == edge else 0.0
                durations.append(max(1e-9, (math.dist(*edge)-credit) / self.steps_per_second))
            elif robot.phase == "acting" and robot.robot_id not in self._reserved_robot_ids():
                durations.append(max(1e-9, robot.action_remaining))
        return min(durations)

    def step(self, elapsed):
        """Advance concurrent motion and pre-existing actions by elapsed seconds."""
        self.simulation_time_s = (
            getattr(self, "simulation_time_s", 0.0) + elapsed
        )
        self._update_actions(0.0)
        acting = {r.robot_id for r in self.robots if r.phase == "acting"}
        self._advance(elapsed)
        self._update_actions(elapsed, eligible_actions=acting)

    def _advance(self, elapsed=None):
        if elapsed is None:
            elapsed = 1.0 / self.steps_per_second
        self._poll_conflict_plans()
        self._release_separated_reroutes()
        self._release_priority_by_lookahead()
        self._release_completed_priority_yields()
        proposals = {
            robot.robot_id: robot.path[min(robot.path_index + 1, len(robot.path) - 1)]
            for robot in self.robots
            if self._is_navigating(robot)
        }
        contact_clusters = check_dynamic_robot_collisions(
            self.robots,
            self.world.robot_radius,
            self.world.grid_size,
            proposals=proposals,
        )
        if self._resolve_contact_clusters(contact_clusters):
            proposals = {
                robot.robot_id: robot.path[
                    min(robot.path_index + 1, len(robot.path) - 1)
                ]
                for robot in self.robots
                if self._is_navigating(robot)
            }
        # Do not accumulate/display progress along an unsafe edge and then
        # snap back when its commit is rejected. Held robots are stationary.
        allowed = self._safe_motion_ids(proposals, set(proposals))
        for robot in self.robots:
            if robot.robot_id not in allowed:
                robot.movement_credit = 0.0
                robot.movement_edge = None
        for robot in self.robots:
            if robot.robot_id not in allowed:
                continue
            edge = (robot.cell, proposals[robot.robot_id])
            if robot.movement_edge != edge:
                robot.movement_edge = edge
                robot.movement_credit = 0.0
            robot.movement_credit += elapsed * self.steps_per_second
            if robot.movement_credit + 1e-9 < math.dist(*edge):
                allowed.remove(robot.robot_id)

        # Some edges are not ready yet; recheck with those robots stationary.
        ready = self._safe_motion_ids(proposals, allowed)
        for robot in self.robots:
            if robot.robot_id in allowed - ready:
                robot.movement_credit = 0.0
                robot.movement_edge = None
        allowed = ready

        arrived = []
        for robot in self.robots:
            if robot.robot_id not in allowed or not self._is_navigating(robot):
                continue
            next_index = min(robot.path_index + 1, len(robot.path) - 1)
            next_cell = robot.path[next_index]
            self._commit_navigation_edge(robot, next_cell, next_index)
            if robot.cell == robot.goal:
                arrived.append(robot)
        # Action completion can install another robot's path. Dispatch only
        # after all movement from this tick has committed.
        for robot in arrived:
            if robot.phase == "parking":
                matches = self._parking_resolution_ids(robot.robot_id)
                if not matches:
                    # An asynchronous plan can be merged/cancelled in the
                    # same tick that its mover reaches the committed parking
                    # endpoint. Restore it from the observed endpoint.
                    self._recover_orphaned_parking(robot)
                    continue
                if len(matches) != 1:
                    raise RuntimeError("Robot belongs to multiple active resolutions")
                self._complete_resolution_step(matches[0], robot)
            else:
                self._begin_action(robot)
        self._release_separated_reroutes()

    def _safe_motion_ids(self, proposals, allowed):
        """Remove unsafe simultaneous edges, including newly stationary blockers."""
        allowed = set(allowed)
        clearance = 2.0 * self.world.robot_radius / self.world.grid_size
        while True:
            blocked = set()
            for index, first in enumerate(self.robots):
                for second in self.robots[index + 1:]:
                    a = proposals[first.robot_id] if first.robot_id in allowed else first.cell
                    b = proposals[second.robot_id] if second.robot_id in allowed else second.cell
                    minimum = swept_separation(first.cell, a, second.cell, b)
                    initial = math.dist(first.cell, second.cell)
                    # Legacy worlds may start touching: permit separation only.
                    safe = minimum >= clearance - 1e-9
                    if initial < clearance:
                        safe = minimum >= initial - 1e-9 and math.dist(a, b) > initial + 1e-9
                    if not safe:
                        moving = {first.robot_id, second.robot_id} & allowed
                        # A retreat may be safe while the released priority
                        # robot is not yet allowed to advance. Stopping both
                        # would prevent the retreat from ever clearing space.
                        solo_unsafe = set()
                        for robot, endpoint, other in ((first, a, second), (second, b, first)):
                            if robot.robot_id not in moving:
                                continue
                            solo_min = swept_separation(robot.cell, endpoint, other.cell, other.cell)
                            solo_safe = solo_min >= clearance - 1e-9
                            if initial < clearance:
                                solo_safe = solo_min >= initial - 1e-9 and math.dist(endpoint, other.cell) > initial + 1e-9
                            if not solo_safe:
                                solo_unsafe.add(robot.robot_id)
                        blocked.update(solo_unsafe or moving)
            if not blocked:
                break
            allowed.difference_update(blocked)
        return allowed

    def _commit_navigation_edge(self, robot, next_cell, next_index):
        """Commit an already safety-checked edge (also used by fixed-plan execution)."""
        robot.travelled += math.dist(robot.cell, next_cell) * self.world.grid_size
        robot.movement_credit = 0.0
        robot.movement_edge = None
        robot.cell = next_cell
        robot.path_index = next_index


    def run(self):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW_NAME, self.width, self.height)
        cv2.setMouseCallback(WINDOW_NAME, self._on_mouse)
        last_frame = time.monotonic()
        try:
            while True:
                now = time.monotonic()
                elapsed = now - last_frame
                last_frame = now
                if not self.paused:
                    remaining = elapsed
                    while remaining > 1e-9:
                        dt = min(remaining, self.next_event_duration())
                        self.step(dt)
                        remaining -= dt
                cv2.imshow(WINDOW_NAME, self._draw())
                # Keep visualization near 60 FPS instead of busy-spinning;
                # simulation time still follows the actual elapsed wall time.
                frame_ms = max(1, round(1000/60 - (time.monotonic()-now)*1000))
                key = cv2.waitKey(frame_ms) & 0xFF
                if key in (27, ord("q")):
                    return
                if key == ord(" "):
                    self.paused = not self.paused
                elif key == ord("r"):
                    self.reset()
                elif key == ord("p"):
                    self.show_paths = not self.show_paths
        finally:
            self.close()
            cv2.destroyWindow(WINDOW_NAME)

    def close(self):
        """Stop background planning workers without committing late results."""
        if getattr(self, "hypothesis_workers", 1) > 1:
            from core.coordination.dynamic_release import close_hypothesis_pools
            close_hypothesis_pools()
        for pending in getattr(self, "pending_conflict_plans", {}).values():
            pending["future"].cancel()
        self.pending_conflict_plans = {}
        executor = getattr(self, "_planner_executor", None)
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
            self._planner_executor = None


def _local_resolution_time(candidate, robots, participants, navigation_cells,
                           robot_radius, grid_size, speed, objects=None):
    """Replay only current motions/services with the actual release/guard code.

    No task graph, successor dispatch, object semantics, slack or downstream
    goals enter this model. Unknown future departures cannot be credited: a
    candidate that needs them has infinite (uncertified) local release time.
    Reroutes end their intervention at rejoining the original route suffix.
    """
    sim = GridSimulation.__new__(GridSimulation)
    sim.world = SimpleNamespace(navigation_cells=navigation_cells,
        grid_size=grid_size, robot_radius=robot_radius)
    sim.steps_per_second = speed
    sim.robots = deepcopy(robots)
    sim.objects = {}
    sim.tasks = ()
    sim.task_status = {}
    sim.pending_conflict_plans = {}
    sim.active_resolutions = {}
    sim.resolution_history = []
    sim._next_resolution_id = 1
    sim._start_ready_tasks = lambda: None
    sim._resolve_contact_clusters = lambda clusters: False
    sim._poll_conflict_plans = lambda: None
    for robot in sim.robots:
        if robot.current_task is not None:
            duration = float(robot.current_task.get("duration", 0.0))
            destination = GridSimulation._destination_name(robot.current_task)
            robot.current_task = dict(id=robot.robot_id, action="toggle_on",
                object=robot.robot_id, duration=duration, node=[])
            sim.task_status[robot.robot_id] = "running"
            goal = robot.goal or robot.cell
            sim.objects[robot.robot_id] = deepcopy(objects[destination]) if objects is not None else dict(
                cell=goal, cells=frozenset({goal}), interaction_cells=[goal])
    plan = deepcopy(candidate)
    plan["search_stats"] = dict(roots=0, expanded=0, bound_pruned=0, feasible=1)
    rejoin = {}
    for rid in plan.get("rerouted_agents", ()):
        route = plan["preferred_paths"][rid]
        nominal = _snapshot_remaining_path(next(r for r in robots if r.robot_id == rid))
        suffix = 0
        while suffix < min(len(route), len(nominal)) and route[-1-suffix] == nominal[-1-suffix]:
            suffix += 1
        rejoin[rid] = route[len(route) - max(1, suffix)]
    remaining_rejoins = set(rejoin)
    total_length = sum(path_length(_snapshot_remaining_path(r)) for r in robots)
    total_length += sum(path_length(s["path"]) for s in plan.get("relocations", ()))
    total_length += sum(path_length(p) for p in plan.get("preferred_paths", {}).values())
    horizon = total_length / speed + sum(
        r.action_remaining + float((r.current_task or {}).get("duration", 0)) for r in robots) + 2 / speed
    elapsed = 0.0
    last_state = None
    stalled_steps = 0
    with redirect_stdout(io.StringIO()):
        if plan["strategy"] == "relocate":
            resolution_id = sim._begin_resolution_plan(plan, participants)
            if resolution_id in sim.active_resolutions:
                sim.active_resolutions[resolution_id]["fixed_service_robots"] = {
                    r.robot_id for r in robots if r.phase == "acting"}
        elif plan["strategy"] == "short_replan":
            sim._begin_reroute_plan(plan, participants)
        elif plan["strategy"] == "service_reroute":
            worker = sim._robot(plan["rerouted_agents"][0])
            worker.path = list(plan["preferred_paths"][worker.robot_id])
            worker.path_index = 0
            worker.movement_credit = 0.0
            worker.movement_edge = None
        while elapsed <= horizon:
            sim._release_separated_reroutes()
            sim._release_priority_by_lookahead()
            # Local-Delay ends when relocation has produced body-clear holding
            # poses and the priority robot has been released.  Continuation
            # A* computation and travel toward task goals happen after the
            # robots can resume nominal execution and therefore are not part
            # of immediate conflict-resolution time.
            yield_waits = [
                resolution
                for resolution in sim.active_resolutions.values()
                if resolution.get("kind") == "yield_wait"
            ]
            if yield_waits and len(yield_waits) == len(sim.active_resolutions):
                clearance = 2.0 * robot_radius / grid_size
                if all(
                    all(
                        math.dist(
                            sim._robot(resolution["priority_robot"]).cell,
                            sim._robot(robot_id).cell,
                        ) > clearance
                        for robot_id in (
                            resolution["participants"]
                            - {resolution["priority_robot"]}
                        )
                    )
                    for resolution in yield_waits
                ):
                    return elapsed
            sim._release_completed_priority_yields()
            remaining_rejoins = {rid for rid in remaining_rejoins if sim._robot(rid).cell != rejoin[rid]}
            proposals = {r.robot_id: r.path[min(r.path_index + 1, len(r.path) - 1)]
                         for r in sim.robots if sim._is_navigating(r) and r.path}
            conflicts = check_dynamic_robot_collisions(sim.robots, robot_radius, grid_size, proposals)
            blocked = any(participants.intersection(r.robot_id for r in group) for group in conflicts)
            if not sim.active_resolutions and not remaining_rejoins and not blocked:
                return elapsed
            state = tuple((r.cell, r.phase, r.path_index, r.action_remaining) for r in sim.robots)
            stalled_steps = stalled_steps + 1 if state == last_state else 0
            last_state = state
            if stalled_steps >= 3:
                return math.inf
            dt = sim.next_event_duration()
            if dt < 1e-8:
                dt = 1 / speed
            sim.step(dt)
            elapsed += dt
    return math.inf


def run_grid_simulation(world_file, *, speed=8.0, selection_policy="marco",
                              planner_workers=None, release_prediction_model="dynamic_events_guarded",
                              hypothesis_workers=1, allow_composed_clearance=True):
    GridSimulation(world_file, speed=speed, selection_policy=selection_policy,
                         planner_workers=planner_workers,
                         hypothesis_workers=hypothesis_workers,
                         release_prediction_model=release_prediction_model,
                         allow_composed_clearance=allow_composed_clearance).run()
