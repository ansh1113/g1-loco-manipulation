"""Dex3 hands: gripping, carrying and setting down an object."""

import numpy as np
import pytest

from g1loco.bench import random_delivery
from g1loco.delivery import Delivery
from g1loco.geometry import rot_exp, rot_log
from g1loco.hands import HandController
from g1loco.model import Item, Robot, Scene, build_model
from g1loco.realism import Reality
from g1loco.sim import Simulation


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


@pytest.mark.parametrize("seed, reality", [(1, None), (2, Reality.sample(2))])
def test_delivers_an_object(seed, reality):
    result = Delivery(*random_delivery(seed), reality=reality).run()
    assert result.grasped and result.delivered and not result.fallen
    assert result.error < 0.05
