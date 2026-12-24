"""Walk-to-and-touch missions: stance selection, footstep planning, walking and reaching,
executed back to back in a single simulation."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .geometry import rot2, wrap, yaw_of
from .model import SIDES, SIGN, Block, Item, Obstacle, Scene
from .planning.footsteps import FootstepPlanner, Plan
from .planning.terrain import TerrainPlanner
from .sim import Simulation


@dataclass
class ReachConfig:
    forward: float = 0.36  # target position in the body frame at the chosen stance
    lateral: float = 0.14
    spare: float = 0.04  # change of both that the arm can make up for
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


def choose_stance(planner: FootstepPlanner, start, target, cfg: ReachConfig, tries: int = 4,
                  first_swing: str = "left", near=None, hands=SIDES):
    """Pick the cheapest reachable stance around the target, over headings and hands. In a tight
    spot where none works, look at more headings and slightly other distances."""
    around = [(f, s) for f in (0.0, -cfg.spare, cfg.spare) for s in (0.0, -cfg.spare, cfg.spare)]
    for turns, shifts in ((12, around[:1]), (36, around)):
        options = []
        for yaw in (np.arange(turns) - turns // 2) * 2 * np.pi / turns:
            for side in hands:
                for forward, lateral in shifts:
                    xy = target[:2] - rot2(yaw) @ [cfg.forward + forward,
                                                   SIGN[side] * (cfg.lateral + lateral)]
                    feet = [xy + rot2(yaw) @ [0.0, k * 0.11] for k in (1, -1)]
                    if planner.body_free(*xy, yaw) and all(
                            planner.foot_free(*f, yaw) for f in feet):
                        travel = np.hypot(*(xy - start[:2])) + 0.3 * abs(wrap(yaw - start[2]))
                        options.append((travel, side, (xy[0], xy[1], float(yaw))))
        options.sort(key=lambda o: o[0])
        best = None
        for lower_bound, side, pose in options[:tries]:
            if best is not None and lower_bound > best[2].cost:
                break
            plan = planner.plan(start, pose, first_swing, near=near)
            if plan.found and (best is None or plan.cost < best[2].cost):
                best = (side, pose, plan)
        if best is not None:
            return best
    return None


class Mission:
    """With ``vision`` the robot is told where the targets are but nothing else: ground and
    obstacles come from its depth camera, and it replans while walking."""

    def __init__(self, targets, obstacles: list[Obstacle] | None = None,
                 reach: ReachConfig | None = None, blocks: list[Block] | None = None,
                 vision: bool = False, items: list[Item] | None = None, hands: bool = False,
                 ground: dict | None = None, **sim_args):
        self.targets = [np.asarray(t, dtype=float) for t in targets]
        self.reach = reach or ReachConfig()
        scene = Scene(obstacles=list(obstacles or []), targets=self.targets,
                      items=list(items or []), hands=hands,
                      **{"blocks": list(blocks or []), **(ground or {})})
        self.sim = Simulation(scene, vision=vision, **sim_args)
        self.vision = vision
        self.planner = (TerrainPlanner(self.sim.map) if vision
                        else FootstepPlanner(scene.obstacles))
        self.replans = 0

    def run(self, verbose: bool = False) -> MissionResult:
        sim, result = self.sim, MissionResult(False, False, 0.0)
        say = print if verbose else (lambda *_: None)
        ok = sim.run(0.5)
        for k, target in enumerate(self.targets):
            if ok:
                self._look()
            choice = (choose_stance(self.planner, body_pose(sim), sim.locate(target), self.reach)
                      if ok else None)
            if choice is None:
                break
            side, pose, plan = choice
            result.plans.append(plan)
            sim.note(f"Walking to target {k + 1}")
            say(f"[{sim.time:5.1f}s] target {k + 1}: {len(plan.steps)} footsteps, {side} hand")
            if self.vision:
                ok, side = self._explore(choice, target)
            else:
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

    def _look(self) -> None:
        """Refresh the obstacle positions in the robot's own frame."""
        if self.vision:
            return
        self.planner.obstacles = self.sim.ctrl.mpc.obstacles = [
            Obstacle(*self.sim.locate([o.x, o.y, 0.0])[:2], o.radius, o.height)
            for o in self.sim.scene.obstacles]

    def _walk(self, plan: Plan, tolerance: float = 0.05, corrections: int = 2) -> bool:
        """Execute the plan, then shuffle into place if it ended off target."""
        sim, last = self.sim, plan.steps[-2:]
        if not sim.walk(plan.steps, settle=0.3):
            return False
        for _ in range(corrections):
            error = max(np.linalg.norm(sim.robot.sole(s.side)[0][:2] - s.xy) for s in last)
            if error < tolerance:
                break
            again = last
            if error > 0.12:  # too far to shuffle: plan the way back
                feet = np.mean([s.xy for s in last], axis=0)
                self._look()
                retry = self.planner.plan(body_pose(sim), (*feet, last[-1].yaw))
                again = retry.steps if retry.found and retry.steps else last
            if not sim.walk(again, settle=0.3):
                return False
            last = again[-2:]
        return True

    def _explore(self, choice, target, corrections: int = 2, hands=SIDES,
                 time_limit: float = 60.0) -> tuple[bool, str]:
        """Walk to a stance near the target, revising the plan as the map fills in."""
        sim, ctrl = self.sim, self.sim.ctrl
        side, pose, plan = choice
        ctrl.follow(plan.steps)
        checked, start = sim.map.version, sim.time
        while True:
            while not ctrl.done:
                if not sim.step() or sim.time - start > time_limit:
                    return False, side
                k = ctrl.committed
                if sim.map.version <= checked or k >= len(ctrl.gait.contacts) - 1:
                    continue
                checked = sim.map.version
                ahead = [replace(c, x=float(p[0]), y=float(p[1])) for c, p in
                         zip(ctrl.gait.contacts[k:k + 5], ctrl.world_plan[k:k + 5], strict=True)]
                if self.planner.still_good(ahead):
                    continue
                new = self._replan(ctrl.gait.contacts[k] if k >= 2 else None, target,
                                   ctrl.world_plan[k + 1], hands)
                if new is not None:
                    side, pose, plan = new
                    if k < 2:  # still standing
                        ctrl.follow(plan.steps)
                    else:
                        ctrl.replan(plan.steps)
                    self.replans += 1
                    sim.note("The map changed: new footstep plan")
                else:
                    checked += 4  # keep going, and look again in half a second
            if not sim.run(0.3):
                return False, side
            last = [replace(s) for s in plan.steps[-2:]]
            error = max(np.linalg.norm(sim.robot.sole(s.side)[0][:2] - s.xy) for s in last)
            if error < 0.05 or corrections == 0:
                return True, side
            corrections -= 1
            if error > 0.12:  # too far to shuffle: plan the way back
                new = self._replan(None, target, None, hands)
                if new is not None:
                    side, pose, plan = new
                    last = plan.steps
            ctrl.follow(last)

    def _replan(self, foot, target, near, hands=SIDES):
        """New plan from the foot that is landing, or from standing on both."""
        if foot is None:
            return choose_stance(self.planner, body_pose(self.sim), self.sim.locate(target),
                                 self.reach, hands=hands)
        c, s = np.cos(foot.yaw), np.sin(foot.yaw)
        half = SIGN[foot.side] * self.planner.cfg.width / 2
        start = (foot.x + half * s, foot.y - half * c, foot.yaw)
        first = "right" if foot.side == "left" else "left"
        return choose_stance(self.planner, start, self.sim.locate(target), self.reach,
                             first_swing=first, near=near, hands=hands)

    def _touch(self, side: str, target) -> tuple[bool, float]:
        """Minimum-jerk reach, hold, and return. Returns (upright, palm error at the hold)."""
        sim, cfg = self.sim, self.reach
        home = sim.robot.palm(side)[0]
        seen = np.mean([sim.locate(target) for _ in range(10)], axis=0)
        if not self._move(side, home, seen, cfg.duration):
            return False, np.inf
        if not sim.run(cfg.hold):
            return False, np.inf
        error = float(np.linalg.norm(sim.truth.palm(side)[0] - target))
        ok = self._move(side, seen, home, cfg.duration)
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
