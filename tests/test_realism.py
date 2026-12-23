"""The controller on robots it does not know, with only the sensors a real G1 has."""

import numpy as np
import pytest

from g1loco.model import SIDES, build_model
from g1loco.realism import Reality
from g1loco.sim import Simulation
from g1loco.walking.gait import straight_steps


def test_randomisation_is_reproducible_and_leaves_the_nominal_model_alone():
    assert Reality.sample(3) == Reality.sample(3) != Reality.sample(4)
    a, b = build_model(), build_model()
    Reality.sample(3).perturb(a)
    assert not np.allclose(a.body_mass, b.body_mass)
    sim = Simulation(reality=Reality.sample(3))
    assert np.allclose(sim.robot.m.body_mass, b.body_mass)
    assert np.allclose(sim.m.body_mass, a.body_mass)


def test_estimator_never_reads_the_true_state():
    """Moving the world under the robot changes nothing the controller sees."""
    seen = []
    for shift in (0.0, 5.0):
        sim = Simulation(reality=Reality(seed=1))
        sim.d.qpos[0] += shift
        for _ in range(50):
            sim.step()
        seen.append(sim.robot.d.qpos.copy())
    assert np.allclose(seen[0], seen[1], atol=1e-6)


def test_foot_forces_are_inferred_from_joint_torques():
    sim = Simulation(reality=Reality(seed=2))
    assert sim.run(1.0)
    real = sim.foot_forces()
    for s in SIDES:
        assert sim.estimator.force[s] == pytest.approx(real[s], abs=30)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_walks_on_an_unknown_robot(seed):
    sim = Simulation(reality=Reality.sample(seed))
    assert sim.run(0.5) and sim.walk(straight_steps(1.0, 0.2))
    believed = np.mean([sim.robot.sole(s)[0][:2] for s in SIDES], axis=0)
    real = np.mean([sim.truth.sole(s)[0][:2] for s in SIDES], axis=0)
    assert np.linalg.norm(believed - real) < 0.10, "position drift"
    assert np.allclose(real, [1.0, 0.0], atol=0.15)
