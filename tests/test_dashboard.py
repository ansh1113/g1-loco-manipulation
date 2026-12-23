"""The four-panel video needs the robot's own view of the world to be recorded."""

import numpy as np
import pytest

from g1loco.dashboard import _collect
from g1loco.model import Block, Scene
from g1loco.sim import Simulation


def test_records_what_the_robot_sees():
    sim = Simulation(Scene(blocks=[Block(1.0, 0.0, 0.3, 1.0, 0.08)]), record=True, vision=True)
    assert sim.run(0.5)
    frame = _collect(sim, [0.4])[0]
    assert frame["view"]["depth"].size == np.prod(sim.camera.cfg.rays)
    assert np.nanpercentile(frame["view"]["height"], 90) == pytest.approx(0.08, abs=0.02)
    assert frame["forces"][-1].sum() == pytest.approx(100, abs=5)  # % of body weight
