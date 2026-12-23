"""Footstep planning on an elevation map instead of a list of obstacles.

Same lattice, same A*; only the tests change. A foothold needs a flat patch as large as the
sole, consecutive footholds may differ in height by one stair, the swing foot must get over
whatever lies in between, and the body keeps its distance from anything tall. Ground that has
not been seen yet is assumed to continue at the height of its surroundings, and the plan is
revised as soon as the camera knows better.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry import rot2
from ..perception import HeightMap
from .footsteps import FootstepPlanner, Plan, PlannerConfig

COM_HEIGHT = 0.65  # of the walking robot above its feet (m), rounded


@dataclass
class TerrainConfig(PlannerConfig):
    max_expansions: int = 3_000
    epsilon: float = 1.6
    greedy: tuple = (3.0, 8.0)  # heuristic inflation for further tries when that runs out
    body_radius: float = 0.30  # the map already draws objects a little larger
    max_rise: float = 0.09  # height difference between consecutive footholds (m)
    max_lift: float = 0.10  # height of what the foot may swing over (m)
    grip: float = 0.32  # share of friction for slope and stride, the rest is for swaying
    min_stride: float = 0.10  # always allowed (m)
    cost_climb: float = 0.6  # per metre of height difference
    cost_rough: float = 4.0  # per metre of height range under the sole, beyond 5 mm
    cost_edge: float = 0.08  # for a foothold with little room around it


class TerrainPlanner(FootstepPlanner):
    def __init__(self, terrain: HeightMap, config: TerrainConfig | None = None):
        super().__init__([], config or TerrainConfig())
        self.terrain = terrain
        self.origin, self.yaw0 = np.zeros(2), 0.0

    def _world(self, x, y):
        c, s = math.cos(self.yaw0), math.sin(self.yaw0)
        return self.origin[0] + c * x - s * y, self.origin[1] + s * x + c * y

    def foot_free(self, x, y, yaw) -> bool:
        maps, p = self.terrain.sole_maps(yaw + self.yaw0), self._world(x, y)
        cell = self.terrain.cell(*p)
        if not maps[0][cell]:
            return False
        # The maps round to a cell and 7.5 degrees, so look closely when an edge is near.
        return maps[5][cell] < 0.015 or self.terrain.foothold(*p, yaw + self.yaw0)[0]

    def body_free(self, bx, by, yaw) -> bool:
        return self._body_clear(*self._world(bx, by), yaw + self.yaw0, self.cfg.body_radius)

    def _body_clear(self, x, y, yaw, radius) -> bool:
        """The same for a pose in the world frame."""
        if self.terrain.clearance(x, y) < radius:
            return False
        if self.load is None:
            return True
        top = self.terrain.top(*self._load_at(x, y, yaw), self.load.radius)
        return top - self.terrain.top(x, y, 0.0) <= self.load.underside

    def _height(self, x, y, yaw) -> float:
        maps = self.terrain.sole_maps(yaw + self.yaw0)
        return float(maps[1][self.terrain.cell(*self._world(x, y))])

    def _seen(self, x, y, yaw) -> bool:
        return bool(self.terrain.sole_maps(yaw + self.yaw0)[3][
            self.terrain.cell(*self._world(x, y))])

    def _top(self, start, end) -> float:
        """Highest ground under the sole on its way between two poses (x, y, yaw)."""
        high = self.terrain.sole_maps(end[2] + self.yaw0)[2]
        a, b = self._world(*start[:2]), self._world(*end[:2])
        return max(float(high[self.terrain.cell(a[0] + s * (b[0] - a[0]),
                                                a[1] + s * (b[1] - a[1]))])
                   for s in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0))

    def swing_free(self, start, end) -> bool:
        if not (self._seen(*start[:3]) and self._seen(*end[:3])):
            return True
        z = min(self._height(*start[:3]), self._height(*end[:3]))
        return self._top(start, end) - z < self.cfg.max_lift + self.cfg.max_rise

    def _longest(self, gradient: float) -> float:
        """Longest stride on a slope. Its gradient takes up friction, and so does catching the
        body at every step: at touchdown it is half a stride behind the foot, which takes a
        horizontal force of (stride / 2) / (height of the centre of mass) times the weight."""
        return max(self.cfg.min_stride, 2 * COM_HEIGHT * (self.cfg.grip - gradient))

    def _edge_cost(self, node, nxt, pose) -> float:
        here = (node[0] * self.cfg.cell, node[1] * self.cfg.cell, node[2] * self.dtheta)
        maps = self.terrain.sole_maps(pose[2] + self.yaw0)
        cell = self.terrain.cell(*self._world(*pose[:2]))
        cost = self.cfg.cost_rough * max(0.0, float(maps[4][cell]) - 0.005)
        cost += self.cfg.cost_edge * min(1.0, float(maps[5][cell]) / 0.02)
        z0, z1 = self._height(*here), self._height(*pose)
        if not (self._seen(*here) and self._seen(*pose)):
            return cost  # the camera will tell
        if abs(z1 - z0) > self.cfg.max_rise:
            return math.inf
        # The swing foot passes beside the stance foot; look at both halves of its way.
        mid = self._beside(*here[:2], node[2], node[3])
        gradient = max(maps[6][cell], self.terrain.sole_maps(here[2] + self.yaw0)[6][
            self.terrain.cell(*self._world(*here[:2]))])
        if gradient > 0.0 and math.dist(mid[:2], pose[:2]) > self._longest(gradient) + 1e-6:
            return math.inf
        if self._top(mid, pose) - min(z0, z1) > self.cfg.max_lift:
            return math.inf
        return cost + self.cfg.cost_climb * abs(z1 - z0)

    def plan(self, start, goal, first_swing: str = "left", epsilon: float | None = None,
             near=None) -> Plan:
        for eps in (epsilon or self.cfg.epsilon, *self.cfg.greedy):
            plan = super().plan(start, goal, first_swing, eps, near)
            if plan.found or plan.expansions < self.cfg.max_expansions:
                break
        for s in plan.steps:
            _, s.z, s.slope = self.terrain.surface(s.x, s.y, s.yaw)
        return plan

    def still_good(self, steps, slack: float = 0.03) -> bool:
        """Do footholds planned on an older map still hold up, and is the body clear?

        The first step is the one the robot is already committed to. No new plan can change
        it, so it only counts as the place the next one starts from.
        """
        z = last = None
        for i, s in enumerate(steps):  # changing the next step or two is the most disruptive
            ok, height, slope = self.terrain.surface(s.x, s.y, s.yaw,
                                                    slack=0.012 if i < 3 else 0.008)
            body = np.array(s.xy) - rot2(s.yaw) @ [0.0, (1 if s.side == "left" else -1)
                                                   * self.cfg.width / 2]
            clear = self._body_clear(*body, s.yaw, self.cfg.body_radius - slack)
            if i > 0 and not (ok and clear):
                return False
            if z is not None and abs(height - z) > self.cfg.max_rise + 0.01:
                return False
            if last is not None and np.hypot(*slope) > 0.0:
                stride = np.hypot(*(rot2(s.yaw).T @ (np.subtract(s.xy, last.xy))
                                    - [0.0, (1 if s.side == "left" else -1) * self.cfg.width]))
                if stride > self._longest(np.hypot(*slope)) + 0.05:
                    return False
            z, last = height, s
        return True
