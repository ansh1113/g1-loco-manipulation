"""Depth camera, height map, planning on uneven ground and walking on it."""

import mujoco
import numpy as np
import pytest

from g1loco.bench import random_course
from g1loco.controller import ControllerConfig
from g1loco.mission import Mission
from g1loco.model import Block, Obstacle, Robot, Scene, build_model
from g1loco.perception import DepthCamera, HeightMap
from g1loco.planning.terrain import TerrainPlanner
from g1loco.sim import Simulation
from g1loco.walking.gait import Footstep

STAIRS = [Block(0.9, 0.0, 0.2, 1.0, 0.06), Block(1.5, 0.0, 0.4, 1.0, 0.12),
          Block(2.1, 0.0, 0.2, 1.0, 0.06)]


def test_camera_maps_the_height_of_a_block():
    scene = Scene(blocks=[Block(1.4, 0.0, 0.4, 0.4, 0.10)])
    m = build_model(scene)
    d = mujoco.MjData(m)
    d.qpos[:] = Robot(m).standing_qpos()
    mujoco.mj_forward(m, d)
    camera, heights, torso = DepthCamera(), HeightMap(), m.body("torso_link").id
    for _ in range(5):
        points = camera.points(camera.shoot(m, d, torso), d.xpos[torso],
                               d.xmat[torso].reshape(3, 3))
        heights.insert(*points)
    seen = heights.count > 0
    top, floor = np.zeros_like(seen), np.zeros_like(seen)
    top[heights.cell(1.1, -0.3)[0]:heights.cell(1.7, 0)[0],
        heights.cell(0, -0.3)[1]:heights.cell(0, 0.3)[1]] = True
    floor[heights.cell(0.4, 0)[0]:heights.cell(0.9, 0)[0],
          heights.cell(0, -0.3)[1]:heights.cell(0, 0.3)[1]] = True
    assert (seen & top).sum() > 50 and (seen & floor).sum() > 50
    assert np.median(heights.height[seen & top]) == pytest.approx(0.10, abs=0.01)
    assert np.median(heights.height[seen & floor]) == pytest.approx(0.0, abs=0.01)


def test_footholds_avoid_edges():
    terrain = HeightMap.from_scene(Scene(blocks=STAIRS))
    ok, height = terrain.foothold(1.45, 0.1, 0.0)
    assert ok and height == pytest.approx(0.12, abs=1e-3)
    assert not terrain.foothold(1.1, 0.1, 0.0)[0]  # half on one step, half on the next


def test_plan_over_stairs_has_flat_footholds():
    terrain = HeightMap.from_scene(Scene(blocks=STAIRS))
    plan = TerrainPlanner(terrain).plan((0, 0, 0), (2.9, 0, 0))
    assert plan.found
    assert max(s.z for s in plan.steps) == pytest.approx(0.12, abs=1e-3)
    assert all(terrain.foothold(s.x, s.y, s.yaw)[0] for s in plan.steps)


def test_climbs_over_stairs():
    scene = Scene(blocks=STAIRS)
    sim = Simulation(scene, config=ControllerConfig.robust(terrain=True))
    sim.ctrl.terrain = HeightMap.from_scene(scene)
    plan = TerrainPlanner(sim.ctrl.terrain).plan((0, 0, 0), (2.9, 0, 0))
    assert sim.run(0.3) and sim.walk(plan.steps)
    assert sim.truth.com[0] > 2.7


def test_finds_its_way_with_the_camera_only():
    targets, obstacles, blocks = random_course(1)
    assert Mission(targets, obstacles, blocks=blocks, vision=True).run().completed


def test_sees_an_obstacle_nobody_mentioned():
    mission = Mission([(1.9, 0.1, 1.0)], [Obstacle(0.9, 0.0, 0.12, 0.10)], vision=True)
    assert not mission.sim.ctrl.obstacles
    assert mission.run().completed


def test_a_foot_is_carried_right_up_to_a_step_edge():
    """Toes 1 cm over an edge: the ground must still press on the sole next to the edge."""
    robot = Robot(build_model(Scene()))
    q = robot.standing_qpos()
    robot.update(q, np.zeros(robot.nv))
    edge = robot.sole("left")[0][0] + robot.contact_points[:, 0].max() - 0.035 - 0.01
    m = build_model(Scene(blocks=[Block(edge - 0.3, 0.0, 0.3, 0.5, 0.065)]))
    d = mujoco.MjData(m)
    d.qpos[:] = q
    d.qpos[2] += 0.065 - 0.002  # pressed 2 mm into the block
    mujoco.mj_forward(m, d)
    foot = m.body("left_ankle_roll_link").id
    touching = [c.pos[0] for c in d.contact if foot in m.geom_bodyid[c.geom]]
    assert max(touching) == pytest.approx(edge, abs=0.003)


@pytest.mark.parametrize("height", [0.08, 0.9])
def test_the_foot_steps_over_low_things_only(height):
    """Brushing past a table must not make the robot try to step over the table."""
    block = Obstacle(0.35, 0.11, 0.08, height)
    sim = Simulation(Scene(obstacles=[block]))
    ctrl = sim.ctrl
    ctrl.terrain = HeightMap.from_scene(sim.scene)
    ctrl.swing_index = 1
    foot, target = np.array([0.0, 0.11]), Footstep("left", 0.6, 0.11, 0.0)
    apex = ctrl._clearance_height(foot, target)
    assert 0.08 + 0.05 < apex < 0.20
