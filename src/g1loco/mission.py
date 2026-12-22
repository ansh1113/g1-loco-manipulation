"""Walk-to-and-touch missions: stance selection, footstep planning, walking and reaching,
executed back to back in a single simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import rot2, wrap, yaw_of
from .model import SIDES, SIGN, Obstacle, Scene
from .planning.footsteps import FootstepPlanner, Plan
from .sim import Simulation


@dataclass
class ReachConfig:
    forward: float = 0.36  # target position in the body frame at the chosen stance
    lateral: float = 0.14
    duration: float = 1.4
    hold: float = 0.5
    tolerance: float = 0.03


@dataclass
class ReachResult:
    target: np.ndarray
    side: str
    error: float
    footsteps: int
    planned_cost: float
    arrival: float
    touched: float
    success: bool


@dataclass
class MissionResult:
    completed: bool
    fallen: bool
    time: float
    reaches: list[ReachResult] = field(default_factory=list)
    plans: list[Plan] = field(default_factory=list)


def min_jerk(s: float) -> tuple[float, float, float]:
    """Unit minimum-jerk profile and its first two derivatives."""
    s = float(np.clip(s, 0.0, 1.0))
    return (10 * s**3 - 15 * s**4 + 6 * s**5, 30 * s**2 - 60 * s**3 + 30 * s**4,
            60 * s - 180 * s**2 + 120 * s**3)


def body_pose(sim: Simulation) -> tuple[float, float, float]:
    """Ground-plane pose of the robot, midway between its feet."""
    feet = [sim.robot.sole(s) for s in SIDES]
    xy = (feet[0][0][:2] + feet[1][0][:2]) / 2
    yaw = [yaw_of(f[1]) for f in feet]
    return float(xy[0]), float(xy[1]), float(yaw[0] + wrap(yaw[1] - yaw[0]) / 2)


def choose_stance(planner: FootstepPlanner, start, target, cfg: ReachConfig, tries: int = 4):
    """Pick the cheapest reachable stance around the target, over headings and hands."""
    options = []
    for yaw in np.arange(-6, 6) * np.pi / 6:
        for side in SIDES:
            xy = target[:2] - rot2(yaw) @ [cfg.forward, SIGN[side] * cfg.lateral]
            feet = [xy + rot2(yaw) @ [0.0, k * 0.11] for k in (1, -1)]
            if planner.body_free(*xy) and all(planner.foot_free(*f, yaw) for f in feet):
                travel = np.hypot(*(xy - start[:2])) + 0.3 * abs(wrap(yaw - start[2]))
                options.append((travel, side, (xy[0], xy[1], float(yaw))))
    options.sort(key=lambda o: o[0])
    best = None
    for lower_bound, side, pose in options[:tries]:
        if best is not None and lower_bound > best[2].cost:
            break
        plan = planner.plan(start, pose)
        if plan.found and (best is None or plan.cost < best[2].cost):
            best = (side, pose, plan)
    return best


class Mission:
    def __init__(self, targets, obstacles: list[Obstacle] | None = None,
                 reach: ReachConfig | None = None, **sim_args):
        self.targets = [np.asarray(t, dtype=float) for t in targets]
        self.reach = reach or ReachConfig()
        scene = Scene(obstacles=list(obstacles or []), targets=self.targets)
        self.sim = Simulation(scene, **sim_args)
        self.planner = FootstepPlanner(scene.obstacles)

    def run(self, verbose: bool = False) -> MissionResult:
        sim, result = self.sim, MissionResult(False, False, 0.0)
        say = print if verbose else (lambda *_: None)
        ok = sim.run(0.5)
        for k, target in enumerate(self.targets):
            choice = choose_stance(self.planner, body_pose(sim), target, self.reach) if ok else None
            if choice is None:
                break
            side, pose, plan = choice
            result.plans.append(plan)
            say(f"[{sim.time:5.1f}s] target {k + 1}: {len(plan.steps)} footsteps, {side} hand")
            ok = self._walk(plan)
            arrival = sim.time
            error = np.inf
            if ok:
                ok, error = self._touch(side, target)
            result.reaches.append(ReachResult(
                target, side, error, len(plan.steps), plan.cost, arrival, sim.time,
                bool(ok and error < self.reach.tolerance)))
            say(f"[{sim.time:5.1f}s]   palm error {100 * error:.1f} cm" if ok else "  fell")
        result.fallen, result.time = sim.fallen, sim.time
        result.completed = len(result.reaches) == len(self.targets) and all(
            r.success for r in result.reaches)
        return result

    def _walk(self, plan: Plan, tolerance: float = 0.05, corrections: int = 2) -> bool:
        """Execute the plan, then shuffle into place if it ended off target."""
        sim, last = self.sim, plan.steps[-2:]
        if not sim.walk(plan.steps, settle=0.3):
            return False
        for _ in range(corrections):
            error = max(np.linalg.norm(sim.robot.sole(s.side)[0][:2] - s.xy) for s in last)
            if error < tolerance:
                break
            if not sim.walk(last, settle=0.3):
                return False
        return True

    def _touch(self, side: str, target) -> tuple[bool, float]:
        """Minimum-jerk reach, hold, and return. Returns (upright, palm error at the hold)."""
        sim, cfg = self.sim, self.reach
        home = sim.robot.palm(side)[0]
        if not self._move(side, home, target, cfg.duration):
            return False, np.inf
        if not sim.run(cfg.hold):
            return False, np.inf
        error = float(np.linalg.norm(sim.robot.palm(side)[0] - target))
        ok = self._move(side, target, home, cfg.duration)
        sim.ctrl.hand_refs.pop(side, None)
        return ok, error

    def _move(self, side, start, end, T) -> bool:
        sim, t0 = self.sim, self.sim.time
        while (t := sim.time - t0) < T:
            s, ds, dds = min_jerk(t / T)
            d = np.asarray(end) - start
            sim.ctrl.hand_refs[side] = (start + s * d, ds * d / T, dds * d / T**2)
            if not sim.step():
                return False
        sim.ctrl.hand_refs[side] = (np.asarray(end), np.zeros(3), np.zeros(3))
        return True
