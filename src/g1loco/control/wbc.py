"""Whole-body controller: one inverse-dynamics QP over all 29 joints.

Decision variables are the generalised accelerations and the contact point forces,
``x = [qdd (35), f (12 per stance foot)]``. Joint torques are eliminated through the
actuated rows of the equations of motion and appear only as inequality limits.

    min   sum_i || w_i (J_i qdd + Jdot_i qd - a_i) ||^2 + momentum + regularisation
    s.t.  floating-base dynamics, stance feet do not accelerate,
          friction pyramids, torque limits, (soft) joint limits
"""

from __future__ import annotations

from dataclasses import dataclass, field

import daqp
import numpy as np

from ..geometry import on_slope, rot_log
from ..model import Robot

INF = 1e30
EQUALITY, SOFT = 5, 8  # daqp constraint sense flags


@dataclass
class Task:
    """Track ``J qdd + bias = acc`` with per-row weights."""

    J: np.ndarray
    bias: np.ndarray
    acc: np.ndarray
    weight: np.ndarray


@dataclass
class WBCConfig:
    friction: float = 0.45  # planning value; the simulated sole has 0.6
    max_normal_force: float = 400.0
    torque_scale: float = 0.95
    contact_damping: float = 20.0
    momentum_gain: float = 4.0
    momentum_weight: tuple = (0.003, 0.003, 0.02)
    qdd_reg: float = 1e-4
    force_reg: float = 1e-5
    limit_horizon: float = 0.05
    sole_use: tuple = (1.0, 1.0)  # share of the sole length and width that carries load


@dataclass
class WBCResult:
    tau: np.ndarray
    qdd: np.ndarray
    forces: dict = field(default_factory=dict)  # side -> (4, 3) world forces
    zmp: np.ndarray | None = None
    ok: bool = True


class WholeBodyController:
    def __init__(self, robot: Robot, config: WBCConfig | None = None):
        self.robot = robot
        self.cfg = config or WBCConfig()
        self.last_tau = np.zeros(robot.nu)
        self.failures = 0
        mu = self.cfg.friction / np.sqrt(2.0)  # inner pyramid of the friction cone
        self.share = 1.0, 1.0  # what the ground allows of it, see walking.softness
        self._pyramid = np.array([[1, 0, -mu], [-1, 0, -mu], [0, 1, -mu], [0, -1, -mu]])

    def _contacts(self) -> np.ndarray:
        points = self.robot.contact_points
        centre = points.mean(0)
        return centre + (points - centre) * [
            self.share[0] * self.cfg.sole_use[0], self.share[1] * self.cfg.sole_use[1], 1.0]

    def solve(self, stance: list[str], tasks: list[Task],
              slopes: dict[str, tuple] | None = None) -> WBCResult:
        """``slopes``: how the ground rises under each stance foot, for its friction cone."""
        r, cfg = self.robot, self.cfg
        nv, nu, nf = r.nv, r.nu, 12 * len(stance)
        n = nv + nf
        H = np.zeros((n, n))
        g = np.zeros(n)

        for t in tasks:
            JW = t.J.T * t.weight
            H[:nv, :nv] += JW @ t.J
            g[:nv] -= JW @ (t.acc - t.bias)

        # Stance feet: Jacobians of every contact point, stacked.
        J_eq = np.zeros((6 * len(stance), nv))
        b_eq = np.zeros(6 * len(stance))
        Jc = np.zeros((nf, nv))
        points = np.zeros((4 * len(stance), 3))
        for k, side in enumerate(stance):
            p, R, J, v, bias = r.frame(r.foot[side])
            J_eq[6 * k : 6 * k + 6] = J
            b_eq[6 * k : 6 * k + 6] = -bias - cfg.contact_damping * v
            for i, local in enumerate(self._contacts()):
                a = R @ local
                row = 12 * k + 3 * i
                skew = np.array([[0, a[2], -a[1]], [-a[2], 0, a[0]], [a[1], -a[0], 0]])
                Jc[row : row + 3] = J[:3] + skew @ J[3:]
                points[4 * k + i] = p + a

        # Centroidal angular momentum rate is linear in the contact forces.
        if nf:
            G = np.zeros((3, nf))
            for i, a in enumerate(points - r.com):
                G[:, 3 * i : 3 * i + 3] = [[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]
            GW = G.T * np.asarray(cfg.momentum_weight)
            H[nv:, nv:] += GW @ G
            g[nv:] -= GW @ (-cfg.momentum_gain * r.angular_momentum())

        H[np.arange(nv), np.arange(nv)] += cfg.qdd_reg
        H[np.arange(nv, n), np.arange(nv, n)] += cfg.force_reg

        m_fric = 4 * len(points)
        rows = 6 + len(b_eq) + nu + m_fric
        A = np.zeros((rows, n))
        lo, hi = np.full(rows, -INF), np.zeros(rows)
        sense = np.zeros(n + rows, dtype=np.int32)

        A[:6, :nv], A[:6, nv:] = r.M[:6], -Jc[:, :6].T
        lo[:6] = hi[:6] = -r.h[:6]
        k = 6 + len(b_eq)
        A[6:k, :nv] = J_eq
        lo[6:k] = hi[6:k] = b_eq
        sense[n : n + k] = EQUALITY

        tau_max = cfg.torque_scale * r.tau_max
        A[k : k + nu, :nv], A[k : k + nu, nv:] = r.M[6:], -Jc[:, 6:].T
        lo[k : k + nu], hi[k : k + nu] = -tau_max - r.h[6:], tau_max - r.h[6:]
        k += nu
        cones = [self._pyramid if not any((slopes or {}).get(s, ())) else
                 self._pyramid @ on_slope(0.0, slopes[s]).T for s in stance]
        for i in range(len(points)):
            A[k + 4 * i : k + 4 * i + 4, nv + 3 * i : nv + 3 * i + 3] = cones[i // 4]

        # Bounds: joint limits as (soft) acceleration limits, unilateral normal forces.
        T = cfg.limit_horizon
        q, qd = r.d.qpos[7:], r.d.qvel[6:]
        lb, ub = np.full(n, -INF), np.full(n, INF)
        lb[6:nv] = 2.0 * (r.q_min - q - T * qd) / T**2
        ub[6:nv] = 2.0 * (r.q_max - q - T * qd) / T**2
        sense[6:nv] = SOFT
        lb[nv:], ub[nv:] = -cfg.max_normal_force, cfg.max_normal_force
        lb[nv + 2 :: 3] = 0.0

        x, _, flag, _ = daqp.solve(H, g, A, np.r_[ub, hi], np.r_[lb, lo], sense)
        if flag <= 0 or not np.all(np.isfinite(x)):
            self.failures += 1
            return WBCResult(self.last_tau, np.zeros(nv), ok=False)

        qdd, f = x[:nv], x[nv:]
        tau = r.M[6:] @ qdd + r.h[6:] - Jc[:, 6:].T @ f
        self.last_tau = np.clip(tau, -r.tau_max, r.tau_max)
        F = f.reshape(-1, 3)
        zmp = None
        if len(F) and F[:, 2].sum() > 1.0:
            zmp = (points[:, :2] * F[:, 2:]).sum(0) / F[:, 2].sum()
        forces = {s: F[4 * i : 4 * i + 4] for i, s in enumerate(stance)}
        return WBCResult(self.last_tau, qdd, forces, zmp)


def pose_task(frame, p_ref, R_ref, v_ref, a_ref, kp, kd, weight) -> Task:
    """6D (linear, angular) PD task on a body frame."""
    p, R, J, v, bias = frame
    err = np.concatenate([p_ref - p, rot_log(R_ref @ R.T)])
    return Task(J, bias, a_ref + kd * (v_ref - v) + kp * err, np.asarray(weight, dtype=float))
