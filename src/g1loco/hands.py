"""Finger control for the Dex3 hands: open, or close with a limited force.

Two fingers wrap around the front of an object and the thumb closes from behind, so an
upright cylinder ends up in a three-point grip between fingers, thumb and palm.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .model import SIDES, SIGN

# Joint targets of the right hand; the left one is mirrored.
OPEN = {"thumb_0": 0.0, "thumb_1": 0.7, "thumb_2": 0.0, "middle_0": 0.0, "middle_1": 0.0,
        "index_0": 0.0, "index_1": 0.0}
CLOSED = {"thumb_0": 0.0, "thumb_1": -0.9, "thumb_2": -1.5, "middle_0": 1.5, "middle_1": 1.7,
          "index_0": 1.5, "index_1": 1.7}
GRIP = {s: np.array([0.112, SIGN[s] * -0.056, 0.0]) for s in SIDES}  # held axis, wrist frame


class HandController:
    """Joint PD in each finger, with a torque limit that sets the grip force."""

    def __init__(self, m: mujoco.MjModel, kp: float = 2.0, kd: float = 0.05,
                 torque: float = 1.2, speed: float = 3.0):
        self.kp, self.kd, self.torque, self.speed = kp, kd, torque, speed
        self.joints, self.dt = {}, m.opt.timestep
        driven = list(m.actuator_trnid[:, 0])
        for s in SIDES:
            joints = {k: m.joint(f"{s}_hand_{k}_joint") for k in OPEN}
            sign = np.array([1.0 if k == "thumb_0" else -SIGN[s] for k in OPEN])
            self.joints[s] = (
                np.array([j.qposadr[0] for j in joints.values()]),
                np.array([j.dofadr[0] for j in joints.values()]),
                np.array([driven.index(j.id) for j in joints.values()]), sign)
        self.goal = dict.fromkeys(SIDES, "open")
        self.target = {s: np.zeros(len(OPEN)) for s in SIDES}

    def open(self, side: str) -> None:
        self.goal[side] = "open"

    def close(self, side: str) -> None:
        self.goal[side] = "closed"

    def step(self, d: mujoco.MjData) -> None:
        for s, (qi, vi, ui, sign) in self.joints.items():
            goal = np.array(list((OPEN if self.goal[s] == "open" else CLOSED).values())) * sign
            step = self.speed * self.dt
            self.target[s] += np.clip(goal - self.target[s], -step, step)
            tau = self.kp * (self.target[s] - d.qpos[qi]) - self.kd * d.qvel[vi]
            d.ctrl[ui] = np.clip(tau, -self.torque, self.torque)

    def aperture(self, d: mujoco.MjData, side: str) -> float:
        """How far the fingers are from fully closed (rad): tells a full hand from an empty one."""
        qi, _, _, sign = self.joints[side]
        q = d.qpos[qi] * sign
        return float(np.mean([CLOSED[k] - v for k, v in zip(OPEN, q, strict=True)
                              if k.endswith("_1") and not k.startswith("thumb")]))
