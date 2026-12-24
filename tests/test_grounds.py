"""Ramps, loose stones and soft ground."""

import numpy as np
import pytest

from g1loco.bench import GROUNDS, random_ground
from g1loco.mission import Mission
from g1loco.model import SIDES, Block, Ramp, Scene, SoftGround
from g1loco.perception import HeightMap
from g1loco.planning.terrain import TerrainPlanner
from g1loco.realism import Reality
from g1loco.sim import Simulation
from g1loco.walking.softness import SoftnessSense


def test_soft_ground_is_a_spring_that_does_not_creep():
    patch = SoftGround(0.0, 0.0, 1.0, 1.0, height=0.04, stiffness=30_000.0)
    sim = Simulation(Scene(soft=[patch]))
    sim.d.qpos[2] += patch.height
    sim.ctrl.reset(*sim.state)
    assert sim.run(1.0)
    start = sim.truth.sole("left")[0][:2].copy()
    assert sim.run(1.0)
    robot = sim.truth
    sink = robot.mass * 9.81 / 2 / patch.stiffness
    for s in SIDES:
        assert patch.height - robot.sole(s)[0][2] == pytest.approx(sink, rel=0.05)
    assert np.linalg.norm(robot.sole("left")[0][:2] - start) < 1e-3
    assert sum(sim.foot_forces().values()) == pytest.approx(robot.mass * 9.81, rel=0.02)


def test_foot_does_not_slide_down_a_ramp():
    ramp = Ramp(0.0, 0.0, 1.0, 1.0, 0.0, 2 * np.tan(np.radians(12)))
    sim = Simulation(Scene(ramps=[ramp]), vision=True)
    sim.map = sim.ctrl.terrain = HeightMap.from_scene(sim.scene)
    sim.d.qpos[2] += ramp.height_at(0.05)
    sim.ctrl.reset(*sim.state)
    assert sim.run(1.0)
    before = [sim.truth.sole(s)[0].copy() for s in SIDES]
    assert sim.run(1.0)
    after = [sim.truth.sole(s)[0] for s in SIDES]
    assert np.linalg.norm(np.subtract(after, before), axis=1).max() < 2e-3


def test_foothold_on_a_ramp_follows_its_slope():
    ramp = Ramp(1.0, 0.0, 0.5, 1.0, 0.0, 0.15)
    ground = HeightMap.from_scene(Scene(ramps=[ramp]))
    for yaw in (0.0, 0.7):
        ok, z, slope = ground.surface(1.0, 0.1, yaw)
        assert ok
        assert z == pytest.approx(ramp.height_at(1.0), abs=5e-3)
        assert slope == pytest.approx((0.15, 0.0), abs=0.02)
    assert ground.surface(0.0, 0.0, 0.0)[2] == (0.0, 0.0)
    assert not ground.foothold(1.5, 0.0, 0.0)[0]  # over the upper edge
    steep = Ramp(1.0, 0.0, 0.5, 1.0, 0.0, 0.45)
    assert not HeightMap.from_scene(Scene(ramps=[steep])).foothold(1.0, 0.0, 0.0)[0]


def test_plans_over_a_ramp():
    ground = HeightMap.from_scene(Scene(ramps=[
        Ramp(1.0, 0.0, 0.4, 1.0, 0.0, 0.12), Ramp(1.8, 0.0, 0.4, 1.0, 0.12, 0.0)]))
    plan = TerrainPlanner(ground).plan((0.0, 0.0, 0.0), (2.8, 0.0, 0.0))
    assert plan.found
    assert {np.sign(round(s.slope[0], 2)) for s in plan.steps} == {-1.0, 0.0, 1.0}


def test_no_foothold_across_a_crest():
    for degrees in (8, 12):
        slope = np.tan(np.radians(degrees))
        ground = HeightMap.from_scene(Scene(blocks=[Block(0.7, 0.0, 0.3, 1.0, slope)],
                                            ramps=[Ramp(1.5, 0.0, 0.5, 1.0, slope, 0.0)]))
        assert not ground.foothold(1.0, 0.0, 0.0)[0]  # the foot would rock on the ridge
        assert ground.foothold(0.85, 0.0, 0.0)[0] and ground.foothold(1.15, 0.0, 0.0)[0]


def test_shorter_strides_on_steep_ground():
    strides = []
    for top in (0.05, 0.25):
        ground = HeightMap.from_scene(Scene(ramps=[Ramp(1.2, 0.0, 0.6, 1.0, 0.0, top)]))
        planner = TerrainPlanner(ground)
        plan = planner.plan((0.75, 0.0, 0.0), (1.65, 0.0, 0.0))
        assert plan.found and planner.still_good(plan.steps)
        strides.append(max(np.diff([s.x for s in plan.steps])))
    assert strides[0] > 0.2 and strides[1] < 0.15


def _step_on(sense: SoftnessSense, give: float, new: bool = False) -> None:
    """Move the weight onto a foot that lands, on ground that gives ``give`` mm per kN."""
    sense.start(new)
    for k in range(60):
        load = min(6.0 * k, 320.0)
        sense.feel(0.002 * k, 1e-6 * give * load, load, 320.0 - load)


def test_feels_soft_ground():
    sense = SoftnessSense()
    _step_on(sense, 0.0)
    assert sense.soft == 0.0 and sense.share == (1.0, 1.0)
    sense.start(new=True)
    assert sense.soft == 0.0 and sense.share[1] < 0.4  # careful on anything new
    _step_on(sense, 30.0, new=True)
    assert 20.0 < sense.give < 31.0
    assert sense.soft == 1.0
    _step_on(sense, 0.0, new=True)
    assert sense.soft == 0.0


def test_careful_only_until_the_foot_carries_the_robot():
    sense, up = SoftnessSense(), np.array([0.0, 0.0, 1.0])
    sense.start(new=True)
    assert sense.share[1] < 0.4
    sense.tilts(up, up)  # the weight moved too fast to feel anything, but the foot stands flat
    assert sense.share == (1.0, 1.0)


def test_lifting_a_foot_does_not_feel_soft():
    sense = SoftnessSense()
    sense.start()
    for k in range(60):  # the load goes away while the foot rises
        sense.feel(0.03 + 0.002 * k, -0.001 * k, 320.0 - 5.0 * k, 5.0 * k)
    assert sense.soft == 0.0


def test_feels_the_weight_shift_after_a_hard_landing():
    sense = SoftnessSense()
    sense.start()
    for k in range(80):
        load = 450.0 if k < 20 else 200.0 + 2.0 * (k - 20)  # the impact, then the weight
        other = 320.0 - 2.0 * k
        sense.feel(0.002 * k, 15e-6 * (load - other), load, other)
    assert 10.0 < 2 * sense.give < 32.0 and sense.soft > 0.0


def test_hard_ground_stays_hard_while_the_foot_settles():
    """A wobble of 1 mm, or weight that rolls back after the bump, is not soft ground."""
    for loads in (np.linspace(150.0, 190.0, 50), np.linspace(200.0, 100.0, 50)):
        sense = SoftnessSense()
        sense.start()
        for k, load in enumerate(loads):
            wobble = 1e-3 * np.sign(loads[-1] - loads[0]) * k / 50
            sense.feel(0.05 + 0.002 * k, wobble, load, 320.0 - load)
            assert sense.soft < 0.05


def test_forgets_a_guess_but_remembers_a_measurement():
    sense = SoftnessSense()
    sense.tilts(np.array([0.0, 0.1, 1.0]), np.array([0.0, 0.0, 1.0]))  # as it landed
    sense.tilts(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.1, 1.0]))
    assert sense.soft == 1.0
    for _ in range(3):
        sense.start()
    assert sense.soft == 0.0
    sense.give = 10.0  # felt a bit soft, and then the foot tips over as well
    sense._measured = True
    sense.tilts(np.array([0.0, 0.1, 1.0]), np.array([0.0, 0.0, 1.0]))
    sense.tilts(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.1, 1.0]))
    for _ in range(3):
        sense.start()
    assert sense.soft == 1.0
    _step_on(sense, 30.0, new=True)
    for _ in range(3):
        sense.start()  # steps that tell nothing
    assert sense.soft == 1.0
    _step_on(sense, 0.0)
    assert sense.soft < 0.1  # one firm step is nearly enough
    _step_on(sense, 0.0)
    assert sense.soft == 0.0


@pytest.mark.parametrize("kind", GROUNDS)
def test_crosses(kind):
    targets, obstacles, ground = random_ground(1, kind)
    assert Mission(targets, obstacles, ground=ground, vision=True).run().completed


def test_imperfect_robot_crosses_soft_ground():
    targets, obstacles, ground = random_ground(2, "soft")
    mission = Mission(targets, obstacles, ground=ground, vision=True, reality=Reality.sample(2))
    assert mission.run().completed
    believed, true = mission.sim.robot.d.qpos[2], mission.sim.d.qpos[2]
    assert abs(believed - true) < 0.06  # it knows that its feet sank
