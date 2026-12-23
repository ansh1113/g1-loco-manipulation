"""Dex3 hands: gripping, carrying and setting down an object."""

import numpy as np
import pytest

from g1loco.bench import random_delivery
from g1loco.delivery import Delivery
from g1loco.geometry import rot_exp, rot_log
from g1loco.hands import HandController
from g1loco.model import Item, Obstacle, Robot, Scene, build_model
from g1loco.perception import HeightMap
from g1loco.planning.footsteps import FootstepPlanner, Load
from g1loco.planning.terrain import TerrainPlanner
from g1loco.realism import Reality
from g1loco.sim import Simulation
from g1loco.walking.gait import Footstep


def test_rotation_vector_round_trip():
    v = np.array([0.4, -0.7, 0.2])
    assert np.allclose(rot_log(rot_exp(v)), v)


def test_controller_model_has_no_fingers_or_objects():
    scene = Scene(hands=True, items=[Item(1.0, 0.0, 0.0)])
    full, controlled = build_model(scene), build_model(scene, controlled=True)
    assert (full.nu, controlled.nu) == (43, 29)
    assert controlled.nq == 36
    assert Robot(controlled).mass == pytest.approx(full.body_subtreemass[1])


def test_empty_hand_is_told_from_an_open_one():
    sim = Simulation(Scene(hands=True))
    assert isinstance(sim.hands, HandController)
    sim.hands.close("left")
    assert sim.run(1.5)
    assert sim.hands.aperture(sim.d, "left") < 0.15 < sim.hands.aperture(sim.d, "right")


@pytest.mark.parametrize("vision", [False, True])
def test_planner_keeps_the_carried_object_off_a_stand(vision):
    stand = Obstacle(1.0, 0.0, 0.07, 0.9)
    planner = (TerrainPlanner(HeightMap.from_scene(Scene(obstacles=[stand]))) if vision
               else FootstepPlanner([stand]))
    here = (0.58, 0.2, 0.0)  # the body is clear, but a right hand held out ahead is not
    assert planner.body_free(*here)
    planner.load = Load(0.3, -0.2, 0.12, underside=0.8)
    assert not planner.body_free(*here)
    assert planner.body_free(0.58, 0.2, np.pi / 2)  # turned away
    planner.load.underside = 0.95  # carried over the top
    assert planner.body_free(*here)


def test_an_arm_does_not_sag_when_it_starts_to_hold():
    sim = Simulation(Scene(), reality=Reality.sample(3))
    r, ctrl = sim.robot, sim.ctrl
    pull = sim.m.body("right_wrist_yaw_link").id
    sim.d.xfrc_applied[pull, 2] = -6.0  # a weight nobody told the controller about
    assert sim.run(0.2)
    goal = r.palm("right")[0] + [0.12, 0.0, 0.10]
    ctrl.hand_refs["right"] = (goal, np.zeros(3), np.zeros(3))
    assert sim.run(2.0)
    before = r.palm("right")[0] - r.d.xpos[r.torso]
    ctrl.hold("right")
    assert sim.run(1.5)
    assert abs(r.palm("right")[0] - r.d.xpos[r.torso] - before)[2] < 0.02


@pytest.mark.parametrize("seed, reality", [(1, None), (2, Reality.sample(2))])
def test_delivers_an_object(seed, reality):
    result = Delivery(*random_delivery(seed), reality=reality).run()
    assert result.grasped and result.delivered and not result.fallen
    assert result.error < 0.05


def test_standing_close_to_a_stand_does_not_spoil_a_good_plan():
    """Just after picking up, the load is still near the stand. No plan can change where the
    robot already is, so that must not make it plan again and again without ever leaving."""
    stand = Obstacle(0.35, 0.0, 0.07, 0.9)
    planner = TerrainPlanner(HeightMap.from_scene(Scene(obstacles=[stand])))
    planner.load = Load(0.30, 0.0, 0.12, 0.85)
    here = Footstep("right", 0.0, -0.11, 0.0)
    away = [Footstep("left", -0.25, 0.11, 0.0), Footstep("right", -0.25, -0.11, 0.0)]
    assert planner.still_good([here, *away])
    assert not planner.still_good([away[0], here, away[0]])  # but do not walk back there


def test_a_placed_object_stays_where_it_was_put():
    items, destination, obstacles = random_delivery(320)  # the retreating hand knocked it over
    result = Delivery(items, destination, obstacles, reality=Reality.sample(320)).run()
    assert result.delivered and result.error < 0.05 and result.tilt < 5.0
