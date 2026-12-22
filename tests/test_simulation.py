"""Closed-loop tests on the full 29-joint model."""

import numpy as np
import pytest

from g1loco.bench import push_simulation
from g1loco.controller import BALANCE_MODES, ControllerConfig
from g1loco.mission import Mission, min_jerk
from g1loco.model import Obstacle
from g1loco.sim import Simulation
from g1loco.walking.gait import straight_steps


def test_stands_still():
    sim = Simulation()
    assert sim.run(2.0)
    assert np.linalg.norm(sim.robot.com_vel) < 0.01
    assert sim.ctrl.wbc.failures == 0


@pytest.mark.parametrize("mode", BALANCE_MODES)
def test_walks_one_metre(mode):
    sim = Simulation(config=ControllerConfig(balance=mode))
    assert sim.walk(straight_steps(1.0, 0.2))
    feet = np.mean([sim.robot.sole(s)[0][:2] for s in ("left", "right")], axis=0)
    assert np.allclose(feet, [1.0, 0.0], atol=0.05)


@pytest.mark.parametrize("direction", [0, 90, 180, 270])
def test_recovers_from_a_push(direction):
    _, ok = push_simulation("full", impulse=5.0, direction=direction, when=2.44)
    assert ok


@pytest.mark.parametrize("direction, when", [(270, 2.44), (90, 2.86)])
def test_recovers_from_a_push_towards_the_swinging_leg(direction, when):
    """The hard case: the foot in the air is about to land inside the balance point."""
    assert push_simulation("full", 10.0, direction, when)[1]


def test_adapting_steps_beats_fixed_steps():
    """A shove that topples the fixed-footstep controller is survivable by stepping."""
    assert not push_simulation("mpc", 10.0, 180, 2.44)[1]
    assert push_simulation("full", 10.0, 180, 2.44)[1]


def test_rl_baseline_walks():
    sim = Simulation(controller="rl")
    sim.ctrl.command[0] = 0.5
    assert sim.run(4.0)
    assert sim.d.qpos[0] > 1.0


def test_mission_touches_target_behind_an_obstacle():
    target = np.array([1.4, 0.2, 0.95])
    obstacles = [Obstacle(0.7, 0.0, 0.10, 0.08), Obstacle(1.4, 0.2, 0.05, 0.85)]
    mission = Mission([target], obstacles)
    result = mission.run()
    assert result.completed, result
    assert result.reaches[0].error < 0.02


def test_min_jerk_boundary_conditions():
    assert min_jerk(0.0) == (0.0, 0.0, 0.0)
    assert min_jerk(1.0) == pytest.approx((1.0, 0.0, 0.0))
