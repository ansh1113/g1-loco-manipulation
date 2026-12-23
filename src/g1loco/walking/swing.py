"""Swing-foot trajectory that can be retargeted mid-flight."""

from __future__ import annotations

import numpy as np

from ..geometry import wrap


def quintic_step(x, v, a, goal, T, dt, v_goal=0.0):
    """Advance (x, v, a) by dt along the quintic reaching (goal, v_goal, 0) in time T."""
    if T <= dt:
        return goal, v_goal + 0.0 * goal, 0.0 * goal
    d = goal - x - v * T - 0.5 * a * T**2
    dv = v_goal - v - a * T
    da = -a
    c3 = (10 * d - 4 * dv * T + 0.5 * da * T**2) / T**3
    c4 = (-15 * d + 7 * dv * T - da * T**2) / T**4
    c5 = (6 * d - 3 * dv * T + 0.5 * da * T**2) / T**5
    t = dt
    return (
        x + v * t + a * t**2 / 2 + c3 * t**3 + c4 * t**4 + c5 * t**5,
        v + a * t + 3 * c3 * t**2 + 4 * c4 * t**3 + 5 * c5 * t**4,
        a + 6 * c3 * t + 12 * c4 * t**2 + 20 * c5 * t**3,
    )


class SwingFoot:
    """Horizontal motion re-solves a quintic to the current target each tick; the vertical
    motion goes up to ``height`` and down to the ground at ``goal_z``, pressing gently into it
    at touchdown. All heights are absolute."""

    def __init__(self, xy, yaw: float, z: float, duration: float, height: float = 0.07,
                 settle: float = 0.06, touchdown_speed: float = -0.10):
        # state rows: position, velocity, acceleration of (x, y, yaw)
        self.s = np.zeros((3, 3))
        self.s[0] = [*xy, yaw]
        self.z = np.array([z, 0.0, 0.0])
        self.duration, self.height = duration, height
        self.settle, self.touchdown_speed = settle, touchdown_speed
        self.t = 0.0
        self.start_z = z

    def lift(self, height: float) -> None:
        """Raise the apex while the foot is still going up."""
        self.height = max(self.height, height)

    def advance(self, dt: float, target_xy, target_yaw: float, goal_z: float = 0.0,
                floor: float = -np.inf):
        """Returns position, yaw, velocity (x, y, z, yaw rate) and matching acceleration."""
        goal = np.array([*target_xy, self.s[0, 2] + wrap(target_yaw - self.s[0, 2])])
        T_xy = max(self.duration - self.settle - self.t, 0.0)  # arrive before touchdown
        self.s = np.array(quintic_step(*self.s, goal, T_xy, dt))
        # Up a step: lift before the toe gets to its edge. Down: descend behind the heel.
        half = float(np.clip(0.45 - 1.6 * (goal_z - self.start_z), 0.28, 0.60)) * self.duration
        if self.t < half:
            self.z = np.array(quintic_step(*self.z, self.height, half - self.t, dt))
        elif self.t < self.duration:
            self.z = np.array(
                quintic_step(*self.z, goal_z, self.duration - self.t, dt, self.touchdown_speed)
            )
        else:  # late contact: keep reaching down
            self.z = np.array([self.z[0] + self.touchdown_speed * dt, self.touchdown_speed, 0.0])
        if self.z[0] < floor and self.z[1] < 0.0:
            self.z = np.array([self.z[0], 0.0, 0.0])
        self.t += dt
        p = np.array([self.s[0, 0], self.s[0, 1], self.z[0]])
        v = np.array([self.s[1, 0], self.s[1, 1], self.z[1], self.s[1, 2]])
        a = np.array([self.s[2, 0], self.s[2, 1], self.z[2], self.s[2, 2]])
        return p, self.s[0, 2], v, a
