"""Optimal footstep planning with A* on a true lattice.

A node is a stance-foot pose ``(ix, iy, heading, side)`` on a 3 cm x 3 cm x 15 deg grid.
Successors are snapped to that grid, so the search graph is finite and nodes are never
merged approximately. The edge cost is

    c = c_step + c_len * |body displacement| + c_turn * |heading change|

where the "body" is the point half a stance width inside the foot. Body displacement obeys
the triangle inequality, so the heuristic below never overestimates (and is consistent),
so plain A* (``epsilon = 1``) is optimal over the lattice. The default ``epsilon = 1.2`` is
weighted A*: much faster, and never more than 20 % worse than the optimum.

An edge is rejected if the landing foot, the swept swing foot, or the body hits an obstacle.
A swing passes the point beside the stance foot, so it is split there: the edge ``w -> u``
checks the second half of the swing that lands at ``u`` and the first half of the next swing,
which leaves ``w``. That keeps edge validity independent of the path taken to ``w``.
The robot swings its foot in a straight line, so the finished plan is checked once more
against the real swings and, if one would clip an obstacle, searched again with more margin.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..geometry import rot2, wrap
from ..model import (
    FOOT_HALF_LENGTH,
    FOOT_HALF_WIDTH,
    NOMINAL_STANCE_WIDTH,
    SIGN,
    Obstacle,
)
from ..walking.gait import Footstep


@dataclass
class PlannerConfig:
    cell: float = 0.03
    headings: int = 24
    width: float = NOMINAL_STANCE_WIDTH
    forward: tuple = (-0.12, 0.0, 0.09, 0.18, 0.24)
    lateral: tuple = (0.0, 0.09)  # outward from the nominal width
    turns: tuple = (-1, 0, 1)  # heading increments; inward turns are limited below
    cost_step: float = 0.05
    cost_length: float = 1.0
    cost_turn: float = 0.15
    cost_change: float = 4.0  # per metre between the first steps of the old and the new plan
    foot_margin: float = 0.04
    body_radius: float = 0.32  # shoulders and swinging arms
    swing_clearance: float = 0.05  # obstacles lower than this could be stepped over
    goal_radius: float = 0.06
    epsilon: float = 1.2  # heuristic inflation, 1.0 = optimal
    max_expansions: int = 200_000


@dataclass
class Plan:
    steps: list[Footstep]
    cost: float
    expansions: int
    found: bool = True
    body_path: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))


@dataclass
class Load:
    """What a hand holds out in front of the body while walking, as an upright cylinder."""

    x: float  # in the body frame
    y: float
    radius: float  # of object and hand together, with some margin
    underside: float  # height above the ground


class FootstepPlanner:
    def __init__(self, obstacles: list[Obstacle] | None = None,
                 config: PlannerConfig | None = None):
        self.cfg = cfg = config or PlannerConfig()
        self.obstacles = obstacles or []
        self.dtheta = 2 * np.pi / cfg.headings
        self._actions = {s: self._make_actions(s) for s in SIGN}
        # Longest body displacement of any snapped edge: normalises the step-count bound.
        self.max_disp = max(a[5] for per in self._actions.values() for h in per for a in h)
        self._free_cache: dict = {}
        self.load: Load | None = None

    # ------------------------------------------------------------------ lattice
    def body(self, x, y, h, side):
        a = h * self.dtheta
        k = SIGN[side] * self.cfg.width / 2
        return x + k * math.sin(a), y - k * math.cos(a)

    def _make_actions(self, stance: str):
        """For each heading: (dix, diy, dh, dx, dy, body displacement, cost)."""
        cfg, swing = self.cfg, "left" if stance == "right" else "right"
        s = SIGN[swing]
        table = []
        for h in range(cfg.headings):
            out = {}
            for f in cfg.forward:
                for lat in cfg.lateral:
                    for dh in cfg.turns:
                        if (dh and lat == 0.0 and dh * s < 0) or (dh and abs(f) > 0.10):
                            continue  # toe-in on a narrow stance, or long turning steps
                        # place the *body* relative to the stance body, then the foot
                        R0 = rot2(h * self.dtheta)
                        R1 = rot2((h + dh) * self.dtheta)
                        mid = R0 @ [f, -SIGN[stance] * cfg.width / 2 + s * lat]
                        foot = mid + R1 @ [0.0, s * cfg.width / 2]
                        ix, iy = np.round(foot / cfg.cell).astype(int)
                        dx, dy = ix * cfg.cell, iy * cfg.cell
                        bx, by = self.body(0.0, 0.0, h, stance)
                        cx, cy = self.body(dx, dy, h + dh, swing)
                        disp = float(math.hypot(cx - bx, cy - by))
                        cost = (cfg.cost_step + cfg.cost_length * disp
                                + cfg.cost_turn * abs(dh) * self.dtheta)
                        out[(int(ix), int(iy), dh)] = (int(ix), int(iy), dh, dx, dy, disp, cost)
            table.append(list(out.values()))
        return table

    def heuristic(self, bx, by, h, goal) -> float:
        cfg = self.cfg
        d = max(0.0, float(math.hypot(bx - goal[0], by - goal[1])) - cfg.goal_radius)
        turn = abs(wrap(h * self.dtheta - goal[2]))
        turn = max(0.0, turn - self.dtheta / 2)
        steps = max(d / self.max_disp, turn / self.dtheta)
        return cfg.cost_step * steps + cfg.cost_length * d + cfg.cost_turn * turn

    # ---------------------------------------------------------------- collision
    @staticmethod
    def _foot_gap(ob: Obstacle, x, y, yaw) -> float:
        """Distance between an obstacle and the sole rectangle (plain floats: hot path)."""
        c, s = math.cos(yaw), math.sin(yaw)
        dx, dy = ob.x - x, ob.y - y
        u = max(abs(c * dx + s * dy) - FOOT_HALF_LENGTH, 0.0)
        v = max(abs(c * dy - s * dx) - FOOT_HALF_WIDTH, 0.0)
        return math.hypot(u, v) - ob.radius

    def foot_free(self, x, y, yaw) -> bool:
        for ob in self.obstacles:
            if abs(ob.x - x) + abs(ob.y - y) > ob.radius + 0.4:
                continue
            if self._foot_gap(ob, x, y, yaw) < self.cfg.foot_margin:
                return False
        return True

    def body_free(self, bx, by, yaw) -> bool:
        """Do the body, and whatever it carries, keep clear of everything tall?"""
        return all(
            math.hypot(ob.x - bx, ob.y - by) >= ob.radius + self.cfg.body_radius
            for ob in self.obstacles if ob.blocks_body
        ) and (self.load is None or self._load_free(*self._load_at(bx, by, yaw)))

    def _load_at(self, bx, by, yaw) -> tuple[float, float]:
        c, s = math.cos(yaw), math.sin(yaw)
        return bx + c * self.load.x - s * self.load.y, by + s * self.load.x + c * self.load.y

    def _load_free(self, x, y) -> bool:
        return all(math.hypot(ob.x - x, ob.y - y) >= ob.radius + self.load.radius
                   for ob in self.obstacles if ob.height > self.load.underside)

    def _pose_free(self, ix, iy, h, side) -> bool:
        key = (ix, iy, h, side)
        if key not in self._free_cache:
            x, y = ix * self.cfg.cell, iy * self.cfg.cell
            self._free_cache[key] = self.foot_free(x, y, h * self.dtheta) and self.body_free(
                *self.body(x, y, h, side), h * self.dtheta
            )
        return self._free_cache[key]

    def swing_free(self, start, end) -> bool:
        """Sweep the swing foot (x, y, yaw) against obstacles taller than the clearance."""
        tall = [o for o in self.obstacles if o.height > self.cfg.swing_clearance]
        for ob in tall:
            mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
            if math.hypot(ob.x - mx, ob.y - my) > ob.radius + 0.6:
                continue
            for s in (0.0, 0.25, 0.5, 0.75):  # the landing pose itself is checked elsewhere
                x, y = start[0] + s * (end[0] - start[0]), start[1] + s * (end[1] - start[1])
                yaw = start[2] + s * wrap(end[2] - start[2])
                if self._foot_gap(ob, x, y, yaw) < 0.6 * self.cfg.foot_margin:
                    return False
        return True

    def _beside(self, x, y, h, side):
        """Pose of the other foot when it passes square beside the foot (x, y, h, side)."""
        a, w = h * self.dtheta, SIGN[side] * self.cfg.width
        return x + w * math.sin(a), y - w * math.cos(a), a

    def _edge_cost(self, node, nxt, pose) -> float:
        """Cost of the terrain under an edge, infinite if it is blocked."""
        if not self.obstacles:
            return 0.0
        x, y = node[0] * self.cfg.cell, node[1] * self.cfg.cell
        free = self.swing_free(self._beside(x, y, node[2], node[3]), pose) and self.swing_free(
            (x, y, node[2] * self.dtheta), self._beside(pose[0], pose[1], nxt[2], nxt[3])
        )
        return 0.0 if free else math.inf

    # ------------------------------------------------------------------- search
    def plan(self, start, goal, first_swing: str = "left", epsilon: float | None = None,
             near=None) -> Plan:
        """``start`` and ``goal`` are body poses (x, y, yaw). Feet end square at the goal.

        ``near`` is where the first step would have gone under the plan being replaced: a
        walking robot has momentum, so the new plan should not start in another direction.
        """
        cfg = self.cfg
        goal = (float(goal[0]), float(goal[1]), float(wrap(goal[2] if len(goal) > 2 else 0.0)))
        # Plan in the start frame so the initial stance lies exactly on the lattice.
        origin, yaw0 = np.array(start[:2], dtype=float), float(start[2])
        local = object.__new__(type(self))
        local.__dict__.update(self.__dict__)
        inv = rot2(-yaw0)
        local.obstacles = [
            Obstacle(*(inv @ ([o.x, o.y] - origin)), o.radius, o.height) for o in self.obstacles
        ]
        g = (*(inv @ (np.array(goal[:2]) - origin)), wrap(goal[2] - yaw0))
        local.near = None if near is None else inv @ (np.asarray(near) - origin)
        epsilon = self.cfg.epsilon if epsilon is None else epsilon
        n = 0
        for extra in (0.0, 0.02, 0.04, 0.06):
            local.cfg = replace(cfg, foot_margin=cfg.foot_margin + extra)
            local.origin, local.yaw0 = origin, yaw0
            local._free_cache = {}
            path, cost, k = local._search(g, first_swing, epsilon)
            n += k
            if path is None:
                return Plan([], np.inf, n, found=False)
            path += local._square_up(path, g)
            local.cfg = cfg
            if all(local.swing_free(a, b)
                   for a, b in zip(path, path[2:], strict=False)):
                break
        else:
            return Plan([], np.inf, n, found=False)
        R = rot2(yaw0)
        steps = [Footstep(s, *(origin + R @ [x, y]), float(wrap(a + yaw0))) for x, y, a, s in path]
        k = [SIGN[s.side] * cfg.width / 2 for s in steps]
        body = np.array([[s.x + w * np.sin(s.yaw), s.y - w * np.cos(s.yaw)]
                         for s, w in zip(steps, k, strict=True)])
        return Plan(steps[2:], cost, n, True, body)

    def _search(self, goal, first_swing, epsilon):
        cfg = self.cfg
        stance = "right" if first_swing == "left" else "left"
        iy = int(round(cfg.width / 2 / cfg.cell))
        node0 = (0, int(SIGN[stance]) * iy, 0, stance)
        swing0 = (0.0, SIGN[first_swing] * iy * cfg.cell, 0.0, first_swing)
        best = {node0: 0.0}
        parent = {node0: None}
        closed = set()
        heap = [(0.0, 0, node0)]
        count = 0
        other = {"left": "right", "right": "left"}
        n = 0
        goal_node = None
        while heap and n < cfg.max_expansions:
            _, _, node = heapq.heappop(heap)
            if node in closed:
                continue
            closed.add(node)
            n += 1
            ix, iy, h, side = node
            x, y = ix * cfg.cell, iy * cfg.cell
            if self._is_goal(x, y, h, side, goal):
                goal_node = node
                break
            swing = other[side]
            for dix, diy, dh, _, _, _, c in self._actions[side][h]:
                nxt = (ix + dix, iy + diy, (h + dh) % cfg.headings, swing)
                if nxt in closed:
                    continue
                cost = best[node] + c
                if cost >= best.get(nxt, np.inf) - 1e-12 or not self._pose_free(*nxt):
                    continue
                pose = (nxt[0] * cfg.cell, nxt[1] * cfg.cell, nxt[2] * self.dtheta)
                cost += self._edge_cost(node, nxt, pose)
                if self.near is not None and node == node0:
                    cost += cfg.cost_change * math.hypot(
                        pose[0] - self.near[0], pose[1] - self.near[1])
                if cost >= best.get(nxt, np.inf) - 1e-12:
                    continue
                best[nxt], parent[nxt] = cost, node
                f = cost
                if epsilon > 0:  # epsilon = 0 is Dijkstra
                    bx, by = self.body(pose[0], pose[1], nxt[2], swing)
                    f += epsilon * self.heuristic(bx, by, nxt[2], goal)
                count += 1
                heapq.heappush(heap, (f, count, nxt))
        if goal_node is None:
            return None, np.inf, n
        path = []
        node = goal_node
        while node is not None:
            path.append((node[0] * cfg.cell, node[1] * cfg.cell,
                         float(wrap(node[2] * self.dtheta)), node[3]))
            node = parent[node]
        path.append(swing0)
        return path[::-1], best[goal_node], n

    def _is_goal(self, x, y, h, side, goal) -> bool:
        bx, by = self.body(x, y, h, side)
        return (math.hypot(bx - goal[0], by - goal[1]) <= self.cfg.goal_radius
                and abs(wrap(h * self.dtheta - goal[2])) <= self.dtheta / 2 + 1e-9)

    def _square_up(self, path, goal):
        """Two short closing steps that put both feet exactly at the goal pose."""
        out = []
        side = path[-1][3]
        for _ in range(2):
            side = "left" if side == "right" else "right"
            k = SIGN[side] * self.cfg.width / 2
            out.append((goal[0] - k * np.sin(goal[2]), goal[1] + k * np.cos(goal[2]),
                        goal[2], side))
        return out
