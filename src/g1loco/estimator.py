"""State estimation from what a real G1 measures: joint encoders and one IMU.

A Kalman filter integrates the accelerometer and corrects it with leg kinematics: a foot
that carries weight does not move (Bloesch et al. 2012, with the attitude taken from the
IMU). There are no foot force sensors on the robot, so contact forces are inferred from the
joint torques and the measured motion.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .model import SIDES, SOLE_OFFSET, Robot


@dataclass
class Measurement:
    q: np.ndarray
    dq: np.ndarray
    quat: np.ndarray
    gyro: np.ndarray  # pelvis frame
    accel: np.ndarray  # specific force, pelvis frame


@dataclass
class EstimatorConfig:
    accel_noise: float = 0.2  # process noise density of the velocity (m/s^2)
    bias_walk: float = 0.02
    stance_walk: float = 0.01  # how much a loaded foot may creep (m/s)
    kinematic_noise: float = 0.004  # m
    foot_speed_noise: float = 0.20  # m/s
    slip_speed: float = 0.05  # m/s, beyond this a foot is slipping: distrust it
    height_noise: float = 0.004  # m
    map_noise: float = 0.012  # m, the same when the ground height comes from the map
    loaded: float = 60.0  # N, below this a foot is not trusted as an anchor
    force_filter: float = 0.006  # s
    use_schedule: bool = True  # only trust feet that are also planned to be on the ground
    settle_time: float = 0.02  # s of steady load before a new foot becomes an anchor
    lookahead: float = 0.006  # s, typical delay to compensate


class StateEstimator:
    """State: IMU position and velocity, both sole positions, accelerometer bias."""

    def __init__(self, robot: Robot, config: EstimatorConfig | None = None):
        self.cfg = config or EstimatorConfig()
        self.m = robot.m
        self.d = mujoco.MjData(robot.m)
        self.robot = robot
        self.site = robot.m.site("imu_in_pelvis").id
        self.imu = robot.m.site_pos[self.site].copy()
        self.dt = robot.m.opt.timestep
        self.legs = {s: [6 + i for i, n in enumerate(robot.joint_names) if n.startswith(s) and
                         any(k in n for k in ("hip", "knee", "ankle"))] for s in SIDES}

    def reset(self, qpos) -> None:
        """Start from a known standing pose (the robot is placed at the origin)."""
        self.x, self.P = np.zeros(15), np.eye(15) * 1e-6
        self.P[12:, 12:] = np.eye(3) * 0.1**2
        soles, _, R = self._kinematics(qpos[7:], np.zeros(self.m.nu), qpos[3:7], np.zeros(3))
        self.x[:3] = qpos[:3] + R @ self.imu
        for i, s in enumerate(SIDES):
            self.x[6 + 3 * i : 9 + 3 * i] = self.x[:3] + soles[s]
        self.ground = {s: self.x[8 + 3 * i] for i, s in enumerate(SIDES)}
        self.force = dict.fromkeys(SIDES, 0.5 * self.robot.mass * 9.81)
        self.last_v = None
        self.loaded_for = dict.fromkeys(SIDES, 1.0)

    def _kinematics(self, q, dq, quat, gyro):
        """Sole positions and velocities relative to the IMU, in world axes."""
        m, d = self.m, self.d
        d.qpos[:3], d.qpos[3:7], d.qpos[7:] = 0.0, quat, q
        d.qvel[:3], d.qvel[3:6], d.qvel[6:] = 0.0, gyro, dq
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        R = d.xmat[self.robot.pelvis].reshape(3, 3).copy()
        origin = R @ self.imu
        v0 = R @ np.cross(gyro, self.imu)
        soles, speeds = {}, {}
        J = np.zeros((3, m.nv))
        for s in SIDES:
            b = self.robot.foot[s]
            p = d.xpos[b] + d.xmat[b].reshape(3, 3) @ SOLE_OFFSET
            mujoco.mj_jac(m, d, J, None, p, b)
            soles[s], speeds[s] = p - origin, J @ d.qvel - v0
        return soles, speeds, R

    def update(self, z: Measurement, stance=SIDES, ground=None) -> tuple[np.ndarray, np.ndarray]:
        """One filter step. Returns the estimated (qpos, qvel).

        ``ground`` holds the mapped ground height under each foot; without it the floor is
        assumed to be flat.
        """
        c, dt, x = self.cfg, self.dt, self.x
        height_noise = c.height_noise if ground is None else c.map_noise
        ground = self.ground if ground is None else ground
        soles, speeds, R = self._kinematics(z.q, z.dq, z.quat, z.gyro)
        acc = R @ (z.accel - x[12:]) + self.m.opt.gravity

        F = np.eye(15)
        F[:3, 3:6] = np.eye(3) * dt
        F[3:6, 12:] = -R * dt
        F[:3, 12:] = -0.5 * R * dt**2
        x[:3] += x[3:6] * dt + 0.5 * acc * dt**2
        x[3:6] += acc * dt
        Q = np.zeros(15)
        Q[3:6] = (c.accel_noise * dt) ** 2 * 5
        Q[12:] = (c.bias_walk * dt) ** 2
        for s in SIDES:
            down = self.force[s] > c.loaded and (s in stance or not c.use_schedule)
            self.loaded_for[s] = self.loaded_for[s] + dt if down else 0.0
        trust = {s: self.loaded_for[s] > c.settle_time for s in SIDES}
        for i, s in enumerate(SIDES):
            Q[6 + 3 * i : 9 + 3 * i] = (c.stance_walk**2 * dt) if trust[s] else 1.0
        self.P = F @ self.P @ F.T + np.diag(Q)

        rows, residual, noise = [], [], []
        for i, s in enumerate(SIDES):
            k = 6 + 3 * i
            H = np.zeros((3, 15))
            H[:, k : k + 3], H[:, :3] = np.eye(3), -np.eye(3)
            rows.append(H)
            residual.append(soles[s] - (x[k : k + 3] - x[:3]))
            noise += [c.kinematic_noise**2] * 3
            if trust[s]:
                H = np.zeros((3, 15))
                H[:, 3:6] = np.eye(3)
                rows.append(H)
                slip = -speeds[s] - x[3:6]
                residual.append(slip)
                doubt = max(1.0, np.linalg.norm(slip) / c.slip_speed) ** 4
                noise += [c.foot_speed_noise**2 * doubt] * 3
                H = np.zeros((1, 15))
                H[0, k + 2] = 1.0
                rows.append(H)
                residual.append([ground[s] - x[k + 2]])
                noise.append(height_noise**2)
        H, r = np.vstack(rows), np.concatenate(residual)
        PH = self.P @ H.T
        K = np.linalg.solve(H @ PH + np.diag(noise), PH.T).T
        self.x = x = x + K @ r
        self.P = self.P - K @ PH.T
        self.P = 0.5 * (self.P + self.P.T)

        offset = R @ self.imu
        qpos = np.concatenate([x[:3] - offset, z.quat, z.q])
        qvel = np.concatenate([x[3:6] - R @ np.cross(z.gyro, self.imu), z.gyro, z.dq])
        return qpos, qvel

    def predict(self, qpos, qvel, qdd):
        """Where the robot will be once the next command takes effect."""
        h = self.cfg.lookahead
        if h <= 0.0 or qdd is None:
            return qpos, qvel
        ahead = qpos.copy()
        mujoco.mj_integratePos(self.m, ahead, qvel + 0.5 * h * qdd, h)
        return ahead, qvel + h * qdd

    def update_forces(self, qvel, tau) -> dict[str, float]:
        """Vertical load on each foot from joint torques and measured acceleration.

        Call after ``robot.update`` with the estimated state; ``tau`` is the torque applied
        during the last tick.
        """
        r = self.robot
        if self.last_v is not None and tau is not None:
            a = (qvel - self.last_v) / self.dt
            external = r.M @ a + r.h
            external[6:] -= tau
            blend = 1.0 - np.exp(-self.dt / self.cfg.force_filter)
            for s in SIDES:
                J = r.sole(s)[2][:, self.legs[s]]
                wrench = np.linalg.lstsq(J.T, external[self.legs[s]], rcond=1e-3)[0]
                self.force[s] += blend * (wrench[2] - self.force[s])
        self.last_v = np.array(qvel)
        return dict(self.force)
