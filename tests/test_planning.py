import math

import numpy as np
import pytest

from g1loco.bench import random_mission
from g1loco.geometry import rot2
from g1loco.mission import ReachConfig, choose_stance
from g1loco.model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH, Obstacle
from g1loco.planning.footsteps import FootstepPlanner

OBSTACLES = [
    Obstacle(0.8, 0.05, 0.12, 0.08),
    Obstacle(1.6, 0.45, 0.12, 1.0),
    Obstacle(1.7, -0.35, 0.12, 1.0),
]


def test_reaches_goal_with_square_feet():
    plan = FootstepPlanner(OBSTACLES).plan((0, 0, 0), (2.4, 0.1, 0.4))
    assert plan.found
    a, b = plan.steps[-2:]
    assert {a.side, b.side} == {"left", "right"}
    assert np.allclose((a.xy + b.xy) / 2, [2.4, 0.1])
    assert a.yaw == pytest.approx(0.4) and b.yaw == pytest.approx(0.4)


def test_feet_alternate_and_avoid_obstacles():
    planner = FootstepPlanner(OBSTACLES)
    plan = planner.plan((0, 0, 0), (2.4, 0.0, 0.0))
    for a, b in zip(plan.steps, plan.steps[1:], strict=False):
        assert a.side != b.side
    corners = np.array([[i, j] for i in (-1, 0, 1) for j in (-1, 1)])
    corners = corners * [FOOT_HALF_LENGTH, FOOT_HALF_WIDTH]
    for s in plan.steps:
        c, n = math.cos(s.yaw), math.sin(s.yaw)
        for p in corners @ np.array([[c, n], [-n, c]]) + s.xy:
            for ob in OBSTACLES:
                assert math.hypot(p[0] - ob.x, p[1] - ob.y) > ob.radius


def test_body_keeps_clear_of_tall_obstacles():
    planner = FootstepPlanner(OBSTACLES)
    path = planner.plan((0, 0, 0), (2.4, 0.0, 0.0)).body_path
    for ob in OBSTACLES:
        if ob.blocks_body:
            gap = np.hypot(path[:, 0] - ob.x, path[:, 1] - ob.y).min() - ob.radius
            assert gap > 0.22


@pytest.mark.parametrize("goal", [(0.6, 0.0, 0.0), (0.3, 0.3, 0.5)])
def test_astar_is_optimal_and_default_is_bounded(goal):
    planner = FootstepPlanner([Obstacle(0.35, 0.0, 0.05, 0.08)])
    dijkstra = planner.plan((0, 0, 0), goal, epsilon=0.0)
    astar = planner.plan((0, 0, 0), goal, epsilon=1.0)
    fast = planner.plan((0, 0, 0), goal)
    assert astar.cost == pytest.approx(dijkstra.cost)
    assert astar.expansions < dijkstra.expansions
    assert dijkstra.cost <= fast.cost + 1e-9 <= planner.cfg.epsilon * dijkstra.cost + 1e-6


def test_heuristic_is_consistent():
    planner, goal = FootstepPlanner(), (1.0, 0.5, 1.0)
    for stance, swing in (("left", "right"), ("right", "left")):
        for h in range(planner.cfg.headings):
            b0 = planner.body(0.0, 0.0, h, stance)
            for _, _, dh, dx, dy, _, cost in planner._actions[stance][h]:
                b1 = planner.body(dx, dy, h + dh, swing)
                drop = planner.heuristic(*b0, h, goal) - planner.heuristic(*b1, h + dh, goal)
                assert drop <= cost + 1e-9


def test_planning_is_rotation_equivariant_and_reports_failure():
    planner = FootstepPlanner()
    a = planner.plan((0, 0, 0), (1.0, 0.0, 0.0))
    b = planner.plan((2.0, 1.0, math.pi / 2), (2.0, 2.0, math.pi / 2))
    assert len(a.steps) == len(b.steps) and a.cost == pytest.approx(b.cost)
    ring = [Obstacle(math.cos(t), math.sin(t), 0.2, 1.0) for t in np.arange(0, 6.28, 0.3)]
    boxed = FootstepPlanner(ring).plan((0, 0, 0), (2.5, 0, 0))
    assert not boxed.found and boxed.steps == []


def test_real_swings_clear_low_obstacles():
    """Feet swing in straight lines between footholds; none may clip an obstacle."""
    for seed in range(100, 112):
        targets, obstacles = random_mission(seed)
        planner = FootstepPlanner(obstacles)
        _, _, plan = choose_stance(planner, np.zeros(3), targets[0], ReachConfig())
        for a, b in zip(plan.steps, plan.steps[2:], strict=False):
            for s in np.linspace(0, 1, 15):
                x, y = a.xy + s * (b.xy - a.xy)
                yaw = a.yaw + s * (b.yaw - a.yaw)
                assert all(planner._foot_gap(o, x, y, yaw) > 0 for o in obstacles), seed


def test_finds_a_place_to_stand_in_a_tight_spot():
    """Pillars all around the target, with a gap too narrow for the usual 12 headings."""
    target, gap = np.array([1.5, 0.0, 1.0]), np.radians(185.0)
    pillars = [Obstacle(1.5 + 0.62 * np.cos(a), 0.62 * np.sin(a), 0.05, 0.9)
               for a in np.radians(np.arange(0, 360, 5))
               if abs((a - gap + np.pi) % (2 * np.pi) - np.pi) > np.radians(35)]
    found = choose_stance(FootstepPlanner(pillars), np.zeros(3), target, ReachConfig())
    assert found is not None
    side, (x, y, yaw), plan = found
    assert plan.found
    ahead, left = rot2(yaw).T @ (target[:2] - (x, y))
    assert ahead == pytest.approx(0.36, abs=0.05) and abs(left) == pytest.approx(0.14, abs=0.05)
