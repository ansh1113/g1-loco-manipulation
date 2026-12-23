"""What stands between a controller and a real robot: imperfect model, sensors and motors.

``Reality`` describes one particular robot. ``Reality.sample(seed)`` draws a random one, which
is domain randomisation used as a test: the controller keeps its nominal model and never
learns which robot it was given.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .estimator import Measurement


@dataclass
class Reality:
    seed: int = 0
    # sensors (standard deviations)
    joint_pos_noise: float = 0.0005  # rad
    joint_offset: float = 0.003  # rad, constant calibration error
    joint_vel_noise: float = 0.03  # rad/s
    gyro_noise: float = 0.01  # rad/s
    gyro_bias: float = 0.005
    accel_noise: float = 0.10  # m/s^2
    accel_bias: float = 0.05
    tilt_noise: float = 0.001  # rad, attitude from the IMU's own filter
    tilt_bias: float = 0.005
    yaw_drift: float = 0.001  # rad per sqrt(s)
    camera_noise: float = 0.005  # m, on positions seen from the head
    # timing and motors
    sensor_delay: int = 1  # control ticks (2 ms each)
    command_delay: int = 1
    motor_lag: float = 0.003  # s, first-order torque response
    motor_strength: tuple = (1.0, 1.0)  # range of per-joint torque scaling
    # physical parameters, as ranges of multiplicative or additive error
    mass_scale: tuple = (1.0, 1.0)  # per link
    payload: tuple = (0.0, 0.0)  # kg added to the torso
    com_shift: float = 0.0  # m, torso centre of mass, each axis +-
    friction: tuple = (0.6, 0.6)  # sole friction coefficient
    joint_friction_scale: tuple = (1.0, 1.0)
    armature_scale: tuple = (1.0, 1.0)

    @staticmethod
    def sample(seed: int) -> Reality:
        """A random robot: the full randomisation used in the benchmarks."""
        rng = np.random.default_rng([seed, 1])
        return Reality(
            seed=seed,
            sensor_delay=int(rng.integers(1, 3)), command_delay=int(rng.integers(0, 3)),
            motor_lag=rng.uniform(0.001, 0.005), motor_strength=(0.93, 1.07),
            mass_scale=(0.93, 1.07), payload=(-1.0, 2.0), com_shift=0.015,
            friction=(0.45, 1.0), joint_friction_scale=(0.5, 1.5), armature_scale=(0.8, 1.2),
        )

    def perturb(self, m: mujoco.MjModel) -> None:
        """Turn the nominal model into this robot."""
        rng = np.random.default_rng([self.seed, 2])
        robot = slice(1, None)
        scale = rng.uniform(*self.mass_scale, m.nbody - 1)
        m.body_mass[robot] *= scale
        m.body_inertia[robot] *= scale[:, None]
        torso = m.body("torso_link").id
        m.body_mass[torso] += rng.uniform(*self.payload)
        m.body_ipos[torso] += rng.uniform(-self.com_shift, self.com_shift, 3)
        mu = rng.uniform(*self.friction)
        soles = m.geom_priority > 0
        m.geom_friction[soles, 0] = mu
        m.dof_frictionloss[6:] *= rng.uniform(*self.joint_friction_scale, m.nv - 6)
        m.dof_armature[6:] *= rng.uniform(*self.armature_scale, m.nv - 6)
        mujoco.mj_setConst(m, mujoco.MjData(m))


@dataclass
class MotorCommand:
    """What the G1's motor drives accept: a torque plus gains around a joint state."""

    tau: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    kp: np.ndarray
    kd: np.ndarray


@dataclass
class Hardware:
    """Sensor and motor models of one robot, wrapped around the simulator."""

    m: mujoco.MjModel
    reality: Reality
    qi: np.ndarray  # addresses of the body joints in qpos, qvel and ctrl
    vi: np.ndarray
    ui: np.ndarray
    commands: deque = field(default_factory=deque)
    readings: deque = field(default_factory=deque)

    def __post_init__(self):
        r = self.reality
        self.dt = self.m.opt.timestep  # one control tick
        self.rng = np.random.default_rng([r.seed, 3])
        n = len(self.ui)
        self.joint_offset = self.rng.normal(0, r.joint_offset, n)
        self.gyro_bias = self.rng.normal(0, r.gyro_bias, 3)
        self.accel_bias = self.rng.normal(0, r.accel_bias, 3)
        self.tilt_bias = self.rng.normal(0, r.tilt_bias, 3) * [1, 1, 0]
        self.strength = self.rng.uniform(*r.motor_strength, n)
        self.tau = None
        self.limit = self.m.actuator_forcerange[self.ui, 1]
        self.gyro, self.accel = (
            self.m.sensor(f"imu-pelvis-{k}").adr[0]
            for k in ("angular-velocity", "linear-acceleration"))

    def sense(self, d: mujoco.MjData) -> Measurement:
        """Noisy, delayed joint encoders and pelvis IMU."""
        r, rng = self.reality, self.rng
        self.tilt_bias[2] += rng.normal(0, r.yaw_drift * np.sqrt(self.dt))
        error = np.zeros(4)
        mujoco.mju_axisAngle2Quat(error, np.array([1.0, 0, 0]), 0.0)
        tilt = self.tilt_bias + rng.normal(0, r.tilt_noise, 3)
        angle = np.linalg.norm(tilt)
        mujoco.mju_axisAngle2Quat(error, tilt / max(angle, 1e-12), angle)
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, error, d.qpos[3:7])
        n = len(self.ui)
        self.readings.append(Measurement(
            q=d.qpos[self.qi] + self.joint_offset + rng.normal(0, r.joint_pos_noise, n),
            dq=d.qvel[self.vi] + rng.normal(0, r.joint_vel_noise, n),
            quat=quat,
            gyro=d.sensordata[self.gyro : self.gyro + 3] + self.gyro_bias
            + rng.normal(0, r.gyro_noise, 3),
            accel=d.sensordata[self.accel : self.accel + 3] + self.accel_bias
            + rng.normal(0, r.accel_noise, 3),
        ))
        while len(self.readings) > r.sensor_delay + 1:
            self.readings.popleft()
        return self.readings[0]

    def actuate(self, command: MotorCommand, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """Torque that the motors really produce, from the true joint state.

        The drives close the kp, kd loop on their own encoders, without the bus delay.
        """
        r = self.reality
        self.commands.append(command)
        while len(self.commands) > r.command_delay + 1:
            self.commands.popleft()
        c = self.commands[0]
        q = q + self.joint_offset + self.rng.normal(0, r.joint_pos_noise, len(q))
        dq = dq + self.rng.normal(0, r.joint_vel_noise, len(dq))
        target = c.tau + c.kp * (c.q - q) + c.kd * (c.dq - dq)
        target = np.clip(target, -self.limit, self.limit)
        if self.tau is None:
            self.tau = target.copy()
        blend = 1.0 - np.exp(-self.dt / max(r.motor_lag, 1e-6))
        self.tau += blend * (target - self.tau)
        return self.strength * self.tau
