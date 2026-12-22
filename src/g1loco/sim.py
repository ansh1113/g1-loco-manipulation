"""Closed-loop MuJoCo simulation, disturbances and logging."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .controller import ControllerConfig, LocoManipController
from .model import SIDES, Robot, Scene, build_model
from .rl import RLWalkController


@dataclass
class Push:
    """Constant world-frame force on the torso."""

    start: float
    duration: float
    force: tuple  # (fx, fy) in newtons


class Simulation:
    def __init__(self, scene: Scene | None = None, config: ControllerConfig | None = None,
                 start=(0.0, 0.0, 0.0), pushes: list[Push] | None = None, record: bool = False,
                 controller: str = "wbc"):
        self.scene = scene or Scene()
        self.m = build_model(self.scene)
        self.d = mujoco.MjData(self.m)
        config = config or ControllerConfig()
        self.robot = Robot(self.m, config.crouch)
        self.d.qpos[:] = self.robot.standing_qpos(*start)
        mujoco.mj_forward(self.m, self.d)
        if controller == "rl":
            self.ctrl = RLWalkController(self.robot)
            self.d.qpos[:] = self.ctrl.initial_qpos()
        else:
            config.dt = self.scene.timestep
            self.ctrl = LocoManipController(self.robot, config, self.scene.obstacles)
        self.ctrl.reset(self.d.qpos, self.d.qvel)
        self.pushes = pushes or []
        self.foot_geom = {
            s: {g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == self.robot.foot[s]
                and self.m.geom_contype[g]} for s in SIDES
        }
        self.record = record
        self.log: dict[str, list] = {}
        self.fallen = False

    @property
    def time(self) -> float:
        return float(self.d.time)

    def foot_forces(self) -> dict[str, float]:
        out = dict.fromkeys(SIDES, 0.0)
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
        res = self.ctrl.step(d.qpos, d.qvel, self.foot_forces())
        d.ctrl[:] = res.tau
        d.xfrc_applied[self.robot.torso] = 0.0
        for p in self.pushes:
            if p.start <= d.time < p.start + p.duration:
                d.xfrc_applied[self.robot.torso, :2] += p.force
        mujoco.mj_step(self.m, d)
        self.last = res
        if self.record:
            self._log(res)
        up = 1 - 2 * (d.qpos[4] ** 2 + d.qpos[5] ** 2)
        if self.robot.com[2] < 0.75 * self.ctrl.height or up < 0.6 or not np.isfinite(d.qpos).all():
            self.fallen = True
        return not self.fallen

    def _log(self, res):
        c = self.ctrl
        entry = {
            "t": self.d.time, "qpos": self.d.qpos.copy(), "com": self.robot.com.copy(),
            "com_vel": self.robot.com_vel.copy(), "tau": res.tau.copy(),
            "qvel": self.d.qvel.copy(),
            "zmp": res.zmp if res.zmp is not None else np.full(2, np.nan),
        }
        if isinstance(c, LocoManipController):
            entry |= {"zmp_cmd": c.zmp_cmd.copy(), "com_ref": c.reference([c.t])[0][0]}
            if c.tick % 10 == 1 or "footholds" not in self.log:
                self._footholds = c.upcoming_footholds()
            entry["footholds"] = self._footholds
        entry["push"] = self.d.xfrc_applied[self.robot.torso, :2].copy()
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
