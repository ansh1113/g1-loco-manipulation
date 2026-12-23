"""Baseline: Unitree's pretrained G1 walking policy, run in NumPy.

The published TorchScript policy (unitree_rl_gym, BSD-3) is an LSTM(47 -> 64) followed by
an ELU MLP. Its weights are stored as a small .npz so the project does not need PyTorch.
The policy drives the 12 leg joints; waist and arms are held by joint PD.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .control.wbc import WBCResult
from .geometry import wrap
from .model import ASSETS, Robot
from .realism import MotorCommand

WEIGHTS = ASSETS / "unitree_rl" / "g1_walk_policy.npz"
KP = np.array([100, 100, 100, 150, 40, 40] * 2, dtype=float)
KD = np.array([2, 2, 2, 4, 2, 2] * 2, dtype=float)
DEFAULT = np.array([-0.1, 0.0, 0.0, 0.3, -0.2, 0.0] * 2)
COMMAND_SCALE = np.array([2.0, 2.0, 0.25])


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LSTMPolicy:
    def __init__(self, path=WEIGHTS):
        with np.load(path) as f:
            self.w = {k: f[k].astype(float) for k in f.files}
        self.reset()

    def reset(self):
        self.h, self.c = np.zeros(64), np.zeros(64)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        w = self.w
        z = (w["memory.weight_ih_l0"] @ obs + w["memory.bias_ih_l0"]
             + w["memory.weight_hh_l0"] @ self.h + w["memory.bias_hh_l0"])
        i, f, g, o = z.reshape(4, 64)
        self.c = _sigmoid(f) * self.c + _sigmoid(i) * np.tanh(g)
        self.h = _sigmoid(o) * np.tanh(self.c)
        y = w["actor.0.weight"] @ self.h + w["actor.0.bias"]
        y = np.where(y > 0, y, np.expm1(np.minimum(y, 0)))
        return w["actor.2.weight"] @ y + w["actor.2.bias"]


@dataclass
class RLConfig:
    dt: float = 0.002
    decimation: int = 10  # 50 Hz policy, 500 Hz joint PD
    period: float = 0.8
    heading_gain: float = 1.0
    lateral_gain: float = 0.8


class RLWalkController:
    """Velocity-commanded walking with the same interface as LocoManipController."""

    def __init__(self, robot: Robot, config: RLConfig | None = None, speed: float = 0.4):
        self.robot, self.cfg = robot, config or RLConfig()
        self.policy = LSTMPolicy()
        self.speed = speed
        self.command = np.zeros(3)
        n = robot.nu - 12
        self.kp_upper, self.kd_upper = np.full(n, 60.0), np.full(n, 3.0)
        self.kp_upper[:3], self.kd_upper[:3] = 200.0, 8.0
        self.q_upper = robot.q_stand[12:].copy()

    def reset(self, qpos, qvel):
        self.robot.update(qpos, qvel)
        self.policy.reset()
        self.action, self.target = np.zeros(12), DEFAULT.copy()
        self.height = float(self.robot.com[2])
        self.t, self.tick = 0.0, 0

    def motor_command(self, result=None) -> MotorCommand:
        """Joint PD targets, as on the real robot; gravity compensation for waist and arms."""
        return MotorCommand(
            tau=np.concatenate([np.zeros(12), self.robot.h[18:]]),
            q=np.concatenate([self.target, self.q_upper]), dq=np.zeros(self.robot.nu),
            kp=np.concatenate([KP, self.kp_upper]), kd=np.concatenate([KD, self.kd_upper]))

    def initial_qpos(self) -> np.ndarray:
        r = self.robot
        q = r.standing_qpos()
        q[7:19] = DEFAULT
        r.update(q, np.zeros(r.nv))
        q[2] -= r.sole("left")[0][2]
        return q

    def step(self, qpos, qvel, foot_force) -> WBCResult:
        r, cfg = self.robot, self.cfg
        r.update(qpos, qvel)
        q, dq = qpos[7:], qvel[6:]
        if self.tick % cfg.decimation == 0:
            R = r.d.xmat[r.pelvis].reshape(3, 3)
            yaw = np.arctan2(R[1, 0], R[0, 0])
            # track the x axis: lateral and heading feedback on the velocity command
            cmd = self.command.copy()
            if np.any(cmd):
                cmd[1] += np.clip(-cfg.lateral_gain * qpos[1], -0.3, 0.3)
                cmd[2] += np.clip(-cfg.heading_gain * wrap(yaw), -0.5, 0.5)
            phase = 2 * np.pi * ((self.t % cfg.period) / cfg.period)
            obs = np.concatenate([
                qvel[3:6] * 0.25, -R[2], cmd * COMMAND_SCALE, q[:12] - DEFAULT, dq[:12] * 0.05,
                self.action, [np.sin(phase), np.cos(phase)],
            ])
            self.action = self.policy(obs)
            self.target = DEFAULT + 0.25 * self.action
        c = self.motor_command()
        tau = c.tau + c.kp * (c.q - q) - c.kd * dq
        self.t += cfg.dt
        self.tick += 1
        return WBCResult(np.clip(tau, -r.tau_max, r.tau_max), np.zeros(r.nv))
