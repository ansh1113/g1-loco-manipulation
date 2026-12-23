"""Closed-loop MuJoCo simulation, disturbances and logging.

Without a ``Reality`` the controller reads the true state. With one, it only gets what the
estimator makes of noisy, delayed sensors, and its torques pass through imperfect motors.
``sim.robot`` is always the controller's view; ``sim.truth`` is the real thing.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .controller import ControllerConfig, LocoManipController
from .estimator import EstimatorConfig, StateEstimator
from .geometry import yaw_of
from .hands import HandController
from .model import SIDES, Robot, Scene, build_model
from .perception import DepthCamera, HeightMap
from .realism import Hardware, Reality
from .rl import RLWalkController
from .softground import SoftBed


@dataclass
class Push:
    """Constant world-frame force on the torso."""

    start: float
    duration: float
    force: tuple  # (fx, fy) in newtons


class Simulation:
    def __init__(self, scene: Scene | None = None, config: ControllerConfig | None = None,
                 start=(0.0, 0.0, 0.0), pushes: list[Push] | None = None, record: bool = False,
                 controller: str = "wbc", reality: Reality | None = None,
                 vision: bool = False):
        self.scene = scene or Scene()
        self.m = build_model(self.scene)
        self.d = mujoco.MjData(self.m)
        if config is None:
            config = (ControllerConfig() if reality is None and not vision
                      else ControllerConfig.robust(terrain=vision))
        self.robot = Robot(build_model(self.scene, controlled=True), config.crouch)
        self._index()
        self._truth = self.robot
        self.hardware = self.estimator = None
        if reality is not None:
            reality.perturb(self.m)
            self._truth = Robot(build_model(self.scene, controlled=True), config.crouch)
            self.hardware = Hardware(self.m, reality, self.qi[7:], self.vi[6:], self.ui)
            self.estimator = StateEstimator(self.robot)
        self.d.qpos[self.qi] = self.robot.standing_qpos(*start)
        mujoco.mj_forward(self.m, self.d)
        if controller == "rl":
            self.ctrl = RLWalkController(self.robot)
            self.d.qpos[self.qi] = self.ctrl.initial_qpos()
        else:
            config.dt = self.scene.timestep
            known = [] if vision else self.scene.obstacles  # with a camera: find them yourself
            self.ctrl = LocoManipController(self.robot, config, known)
        mujoco.mj_forward(self.m, self.d)
        self.ctrl.reset(*self.state)
        if self.estimator is not None:
            self.estimator.reset(self.state[0])
        self.hands = HandController(self.m) if self.scene.hands else None
        self._tau = self._qdd = None
        self.camera = self.map = None
        if vision:
            self.camera = DepthCamera(seed=reality.seed if reality else 0)
            self.map = self.ctrl.terrain = HeightMap()
        self.pushes = pushes or []
        self.soft, self._last_command, self._forces = None, None, None
        if self.scene.soft:
            self.soft = SoftBed(self.m, self.scene.soft, self.foot)
            self.m.opt.timestep = self.scene.timestep / self.soft.substeps
        self.foot_geom = {
            s: {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.foot[s]
                and self.m.geom_contype[g]} for s in SIDES
        }
        self.record = record
        self.log: dict[str, list] = {}
        self.views: list[dict] = []  # what the robot saw and believed, one entry per image
        self.events: list[tuple[float, str]] = []
        self.fallen = False

    def _index(self) -> None:
        """Where the controller's 29 joints and main links are in the simulated model."""
        m, joints = self.m, [self.m.joint(n) for n in self.robot.joint_names]
        self.qi = np.r_[0:7, [j.qposadr[0] for j in joints]]
        self.vi = np.r_[0:6, [j.dofadr[0] for j in joints]]
        driven = list(m.actuator_trnid[:, 0])
        self.ui = np.array([driven.index(j.id) for j in joints])
        self.pelvis, self.torso = m.body("pelvis").id, m.body("torso_link").id
        self.foot = {s: m.body(f"{s}_ankle_roll_link").id for s in SIDES}

    @property
    def state(self) -> tuple[np.ndarray, np.ndarray]:
        """True position and velocity of the robot without fingers and loose objects."""
        return self.d.qpos[self.qi], self.d.qvel[self.vi]

    @property
    def time(self) -> float:
        return float(self.d.time)

    @property
    def truth(self) -> Robot:
        """The real robot's kinematics, for measuring results. Not for control."""
        if self._truth is not self.robot:
            self._truth.update(*self.state)
        return self._truth

    def locate(self, point) -> np.ndarray:
        """A world point as the robot sees it: measured relative to its real body and
        expressed in its own, slowly drifting, estimate of the world frame."""
        if self.estimator is None:
            return np.asarray(point, dtype=float)
        d, est = self.d, self.robot.d
        real, believed = (np.zeros((3, 3)) for _ in range(2))
        mujoco.mju_quat2Mat(real.reshape(-1), d.qpos[3:7])
        mujoco.mju_quat2Mat(believed.reshape(-1), est.qpos[3:7])
        noise = self.hardware.rng.normal(0, self.hardware.reality.camera_noise, 3)
        return est.qpos[:3] + believed @ (real.T @ (np.asarray(point) - d.qpos[:3]) + noise)

    def observe(self):
        """(qpos, qvel, foot forces) as the controller gets to know them."""
        if self.estimator is None:
            return *self.state, self._measured_forces()
        stance = getattr(self.ctrl, "stance", SIDES)
        qpos, qvel = self.estimator.update(self.hardware.sense(self.d), stance,
                                           getattr(self.ctrl, "foot_ground", None))
        self.robot.update(qpos, qvel)
        forces = self.estimator.update_forces(qvel, self._tau)
        return *self.estimator.predict(qpos, qvel, self._qdd), forces

    def _measured_forces(self) -> dict[str, float]:
        """On springs the contact forces chatter from tick to tick. Smooth them as the state
        estimator does for the imperfect robots."""
        now = self.foot_forces()
        if self.soft is not None and self._forces is not None:
            blend = 1.0 - np.exp(-self.scene.timestep / EstimatorConfig.force_filter)
            now = {s: old + blend * (now[s] - old) for s, old in self._forces.items()}
        return now

    def foot_forces(self) -> dict[str, float]:
        out = dict.fromkeys(SIDES, 0.0) if self.soft is None else dict(self.soft.load)
        wrench = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for s in SIDES:
                if c.geom[0] in self.foot_geom[s] or c.geom[1] in self.foot_geom[s]:
                    mujoco.mj_contactForce(self.m, self.d, i, wrench)
                    out[s] += wrench[0]
        return out

    def step(self) -> bool:
        """Advance one tick. Returns False once the robot has fallen."""
        if self.fallen:
            return False
        d = self.d
        state = self.observe()
        self._forces = state[2]
        if self.camera is not None and self.ctrl.tick % self._image_ticks == 0:
            self._look()
        res = self.ctrl.step(*state)
        self._tau, self._qdd = res.tau, getattr(res, "qdd", None)
        d.ctrl[self.ui] = res.tau if self.hardware is None else self._motors(res)
        if self.hands is not None:
            self.hands.step(d)
        d.xfrc_applied[self.torso] = 0.0
        for p in self.pushes:
            if p.start <= d.time < p.start + p.duration:
                d.xfrc_applied[self.torso, :2] += p.force
        if self.soft is None:
            mujoco.mj_step(self.m, d)
        else:
            command = self.ctrl.motor_command(res) if self.hardware is None else None
            for _ in range(self.soft.substeps):
                self.soft.apply(d)
                if command is not None:
                    self._damp(res.tau, self._last_command or command)
                mujoco.mj_step(self.m, d)
            self._last_command = command
        self.last = res
        if self.record:
            self._log(res)
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        height = d.subtree_com[self.pelvis, 2] - self._floor()
        if height < 0.75 * self.ctrl.height or up < 0.6 or not np.isfinite(d.qpos).all():
            self.fallen = True
        return not self.fallen

    @property
    def _image_ticks(self) -> int:
        return int(round(self.camera.cfg.period / self.scene.timestep))

    def _look(self) -> None:
        """Take a depth image and add it to the map, at the pose the robot believes in."""
        ranges = self.camera.shoot(self.m, self.d, self.torso)
        d = self.robot.d
        if self.estimator is None:
            self.robot.update(*self.state)
        torso = self.robot.torso
        self.map.insert(*self.camera.points(ranges, d.xpos[torso], d.xmat[torso].reshape(3, 3)))
        self.ctrl.refresh_terrain()
        if self.record:
            i, j = self.map.cell(*d.xpos[torso][:2])
            window = np.s_[max(i - 40, 0) : i + 100, max(j - 56, 0) : j + 57]
            self.views.append({
                "t": self.d.time, "depth": (ranges * self.camera.depth_scale).astype(np.float32),
                "height": np.where(self.map.count > 0, self.map.height, np.nan)[window]
                .astype(np.float32),
                "corner": (window[0].start, window[1].start),
                "drift": float(np.linalg.norm(d.xpos[torso] - self.d.xpos[self.torso]))})

    def note(self, text: str) -> None:
        self.events.append((self.time, text))

    def _damp(self, tau, command) -> None:
        """Torque of ideal motors with the damping of their drives, against the speeds expected
        when the last command was sent. ``Hardware`` has the same for imperfect robots. A rigid
        floor holds the foot still without it, but on springs the foot would start to rock."""
        speed = self.d.qvel[self.vi][6:]
        self.d.ctrl[self.ui] = tau + command.kd * (command.dq - speed)

    def _floor(self) -> float:
        """Height of the lower foot, so that climbing does not look like standing up."""
        if not (self.scene.blocks or self.scene.ramps or self.scene.soft):
            return 0.0
        return max(0.0, min(self.d.xpos[self.foot[s], 2] for s in SIDES) - 0.04)

    def _motors(self, res) -> np.ndarray:
        q, dq = self.state
        return self.hardware.actuate(self.ctrl.motor_command(res), q[7:], dq[6:])

    def _log(self, res):
        c = self.ctrl
        entry = {
            "t": self.d.time, "qpos": self.d.qpos.copy(), "com": self.robot.com.copy(),
            "com_vel": self.robot.com_vel.copy(), "tau": res.tau.copy(),
            "qvel": self.d.qvel[self.vi],
            "zmp": res.zmp if res.zmp is not None else np.full(2, np.nan),
        }
        if isinstance(c, LocoManipController):
            entry |= {"zmp_cmd": c.zmp_cmd.copy(), "com_ref": c.reference([c.t])[0][0]}
            if c.tick % 10 == 1 or "footholds" not in self.log:
                self._footholds = c.upcoming_footholds()
            entry["footholds"] = self._footholds
            entry["feet"] = [(*self.robot.sole(s)[0], yaw_of(self.robot.sole(s)[1]))
                             for s in SIDES]
            entry["stance"] = tuple(s in c.stance for s in SIDES)
            entry["forces"] = [self._forces[s] for s in SIDES]
        entry["push"] = self.d.xfrc_applied[self.torso, :2].copy()
        for k, v in entry.items():
            self.log.setdefault(k, []).append(v)

    def run(self, duration: float) -> bool:
        for _ in range(int(round(duration / self.scene.timestep))):
            if not self.step():
                return False
        return True

    def walk(self, steps, settle: float = 0.5) -> bool:
        """Execute footsteps to completion."""
        self.ctrl.follow(steps)
        while not self.ctrl.done:
            if not self.step():
                return False
        return self.run(settle)
