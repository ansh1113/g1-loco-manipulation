"""The loco-manipulation controller: footsteps in, 29 joint torques out.

    footsteps -> gait schedule -> Kajita preview (reference CoM)
              -> MPC (ZMP + footstep feedback, 100 Hz) -> whole-body QP (500 Hz) -> torques
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .control.wbc import Task, WBCConfig, WBCResult, WholeBodyController, pose_task
from .geometry import convex_hull, polygon_margin, rect, rot_log, rotz, wrap, yaw_of
from .model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH, SIDES, Obstacle, Robot
from .walking.gait import Footstep, Gait, GaitTiming
from .walking.mpc import MPCConfig, WalkingMPC
from .walking.preview import PreviewController
from .walking.swing import SwingFoot
from .walking.timing import TimingConfig, best_remaining_time

BALANCE_MODES = {
    "preview": "Kajita preview reference + CoM PD feedback",
    "mpc": "ZMP feedback MPC, fixed footsteps",
    "mpc_steps": "MPC that may also move the footsteps",
    "full": "MPC with footstep and step-timing adaptation",
}


@dataclass
class ControllerConfig:
    dt: float = 0.002
    mpc_every: int = 5  # MPC runs every this many control ticks (100 Hz)
    balance: str = "full"  # see BALANCE_MODES
    timing: GaitTiming = field(default_factory=GaitTiming)
    step_timing: TimingConfig = field(default_factory=TimingConfig)
    mpc: MPCConfig = field(default_factory=MPCConfig)
    wbc: WBCConfig = field(default_factory=WBCConfig)
    swing_height: float = 0.07
    max_correction: float = 0.05  # how fast the walk returns to the plan (m per step)
    lock_time: float = 0.05  # foothold frozen this long before touchdown
    contact_force: float = 25.0  # early touchdown detection (N)
    preview_kp: float = 25.0  # CoM feedback used by the "preview" baseline
    preview_kd: float = 10.0
    w_com: float = 820.0  # horizontal: must dominate the swing leg's reaction
    w_height: float = 230.0
    crouch: float = 0.45  # hip and ankle pitch of the standing posture (rad)
    w_swing: float = 29.0
    w_pelvis: float = 2.8
    w_torso: float = 0.52
    w_hand: float = 20.0
    w_arm_reaching: float = 0.02  # posture weight of an arm that has a hand task
    hand_ki: float = 400.0
    spin_gain: float = 1.0  # share of the angular momentum the step planner accounts for
    spin_deadband: float = 0.7  # normal walking stays below this (N m s)


class LocoManipController:
    def __init__(self, robot: Robot, config: ControllerConfig | None = None,
                 obstacles: list[Obstacle] | None = None):
        self.robot = robot
        self.cfg = config or ControllerConfig()
        self.wbc = WholeBodyController(robot, self.cfg.wbc)
        self.obstacles = obstacles or []
        self.hand_refs: dict[str, tuple] = {}  # side -> (position, velocity, acceleration)
        self.hand_integral = {s: np.zeros(3) for s in SIDES}
        self.arm_joints = {
            s: [i for i, n in enumerate(robot.joint_names)
                if n.startswith(s) and any(k in n for k in ("shoulder", "elbow", "wrist"))]
            for s in SIDES
        }
        self.q_ref = robot.q_stand.copy()
        self.posture_weight = np.array(
            [self._joint_weight(n) for n in robot.joint_names]
        )
        self.t = 0.0
        self.tick = 0
        self.swing: SwingFoot | None = None
        self.swing_index: int | None = None
        self.gait: Gait | None = None

    @staticmethod
    def _joint_weight(name: str) -> float:
        if "waist" in name:
            return 0.1
        if any(k in name for k in ("hip", "knee", "ankle")):
            return 0.01
        return 0.5

    @property
    def adapts_steps(self) -> bool:
        return self.cfg.balance in ("mpc_steps", "full")

    # ------------------------------------------------------------------ setup
    def reset(self, qpos, qvel) -> None:
        self.robot.update(qpos, qvel)
        r = self.robot
        self.ground = float(np.mean([r.sole(s)[0][2] for s in SIDES]))
        self.height = float(r.com[2] - self.ground)
        self.preview = PreviewController(self.height)
        self.mpc = WalkingMPC(self.height, self.cfg.mpc, self.obstacles)
        self.mpc.cfg.adjust_steps = self.adapts_steps
        self.t, self.tick = 0.0, 0
        self.zmp_cmd = r.com[:2].copy()
        self.follow([])

    def follow(self, steps: list[Footstep]) -> None:
        """Start executing a footstep sequence from the current stance."""
        r = self.robot
        feet = {}
        for s in SIDES:
            p, R, *_ = r.sole(s)
            feet[s] = Footstep(s, p[0], p[1], yaw_of(R))
        steps = [Footstep(s.side, s.x, s.y, s.yaw) for s in steps]
        self.gait = Gait(feet, steps, self.cfg.timing, self.t)
        self.world_plan = [c.xy.copy() for c in self.gait.contacts]
        self.plan_xy = [p.copy() for p in self.world_plan]
        self.swing = self.swing_index = None
        self._plan_reference()

    def _plan_reference(self) -> None:
        """Run ZMP preview over the remaining footsteps from the current CoM state."""
        r = self.robot
        horizon = self.gait.end - self.t + 0.5
        dt = self.preview.dt
        times = self.t + np.arange(int(np.ceil(horizon / dt)) + 1) * dt
        zmp_ref = np.array([self.gait.zmp(s, self.cfg.mpc.zmp_inset) for s in times])
        c, v, a, _ = self.preview.generate(zmp_ref, np.array([r.com[:2], r.com_vel[:2]]))
        self.ref_t, self.ref = times, (c, v, a)
        self.warp = None  # (phase end now, phase end when the reference was planned)
        self.zmp_ref = zmp_ref

    def _can_stop(self, margin: float = 0.01) -> bool:
        """Is the DCM inside the support polygon of both feet?"""
        r = self.robot
        points = []
        for s in SIDES:
            p, R, *_ = r.sole(s)
            points.append(rect(p[:2], yaw_of(R), FOOT_HALF_LENGTH, FOOT_HALF_WIDTH))
        dcm = r.com[:2] + r.com_vel[:2] / self.mpc.omega
        return polygon_margin(dcm, convex_hull(np.vstack(points))) > margin

    def _recover_plan(self, i: int) -> None:
        """Contact i landed off-plan: carry the offset over to the following steps and
        remove it gradually, adding steps if there are not enough left to do so."""
        g = self.gait
        offset = g.contacts[i].xy - self.world_plan[i]
        size = float(np.linalg.norm(offset))
        needed = int(np.ceil(size / self.cfg.max_correction)) if size > 0.02 else 0
        missing = needed - (len(g.contacts) - 1 - i)
        if i == len(g.contacts) - 1 and self._can_stop():
            return  # stable where it is: do not kick off another step while stopping
        if missing > 0:
            extra = []
            for _ in range(missing):
                src = len(self.world_plan) - 2
                c = g.contacts[src]
                self.world_plan.append(self.world_plan[src].copy())
                self.plan_xy.append(self.world_plan[src].copy())
                extra.append(Footstep(c.side, *self.world_plan[src], c.yaw))
                g.contacts.append(extra[-1])
            del g.contacts[-missing:]
            g.extend(extra)
        for j in range(i + 1, len(g.contacts)):
            left = max(0.0, 1.0 - self.cfg.max_correction * (j - i) / max(size, 1e-9))
            self.plan_xy[j] = self.world_plan[j] + left * offset
            c = g.contacts[j]
            g.contacts[j] = Footstep(c.side, *self.plan_xy[j], c.yaw)
        self._plan_reference()

    @property
    def done(self) -> bool:
        return self.t >= self.gait.end

    def reference(self, times):
        """Preview CoM position, velocity and acceleration at the given times."""
        times = np.asarray(times, dtype=float)
        if self.warp is not None:  # step timing changed since the reference was planned
            start, now, planned = self.warp
            inside = start + (times - start) * (planned - start) / max(now - start, 1e-3)
            times = np.where(times < now, inside, times - now + planned)
        f = np.clip((times - self.ref_t[0]) / self.preview.dt, 0, len(self.ref_t) - 1)
        i = np.minimum(f.astype(int), len(self.ref_t) - 2)
        s = (f - i)[:, None]
        return tuple(x[i] * (1 - s) + x[i + 1] * s for x in self.ref)

    # ------------------------------------------------------------------- loop
    def step(self, qpos, qvel, foot_force: dict[str, float]) -> WBCResult:
        r, cfg = self.robot, self.cfg
        r.update(qpos, qvel)
        phase = self._update_phase(foot_force)
        com, vel = r.com[:2], r.com_vel[:2]

        if cfg.balance == "preview":
            c, v, a = (x[0] for x in self.reference([self.t]))
            acc_xy = a + cfg.preview_kp * (c - com) + cfg.preview_kd * (v - vel)
            self.zmp_cmd = com - acc_xy * self.height / 9.81
        else:
            if self.tick % cfg.mpc_every == 0:
                self._run_mpc(com, vel)
            acc_xy = self.mpc.omega**2 * (com - self.zmp_cmd)

        tasks = self._body_tasks(acc_xy)
        if phase.kind == "single":
            stance = [self.gait.contacts[phase.swing - 1].side]
            tasks.append(self._swing_task(phase))
        else:
            stance = list(SIDES)
        self.stance = stance
        result = self.wbc.solve(stance, tasks)
        self.t += cfg.dt
        self.tick += 1
        return result

    def _update_phase(self, foot_force):
        """Advance the contact schedule, using sensed touchdown for early contact."""
        g = self.gait
        phase = g.phase(self.t)
        if self.swing_index is not None:
            side = g.contacts[self.swing_index].side
            early = (phase.swing == self.swing_index and phase.blend(self.t) > 0.75
                     and foot_force[side] > self.cfg.contact_force)
            if early:
                self._retime(self.t - phase.end)
                phase = g.phase(self.t)
            if phase.swing != self.swing_index:  # touchdown: record where it really landed
                p, R, *_ = self.robot.sole(side)
                g.contacts[self.swing_index] = Footstep(side, p[0], p[1], yaw_of(R))
                landed, self.swing, self.swing_index = self.swing_index, None, None
                if self.adapts_steps:
                    self._recover_plan(landed)
                    phase = g.phase(self.t)
        if phase.swing is not None and self.swing_index is None:
            side = g.contacts[phase.swing].side
            p, R, *_ = self.robot.sole(side)
            self.swing = SwingFoot(p[:2], yaw_of(R), p[2] - self.ground,
                                   phase.end - self.t, self.cfg.swing_height)
            self.swing_index = phase.swing
        return phase

    def _retime(self, delta: float) -> None:
        """Change the end of the current single-support phase."""
        g, k = self.gait, self.gait.index(self.t)
        ph = g.phases[k]
        planned = ph.end if self.warp is None or self.warp[0] != ph.start else self.warp[2]
        g.shift(k, delta)
        self.warp = (ph.start, ph.end + delta, planned)
        self.swing.duration += delta

    def _adapt_timing(self, com, vel):
        g, cfg = self.gait, self.cfg
        phase = g.phase(self.t)
        if phase.swing is None or phase.swing != self.swing_index:
            return
        w = self.mpc.omega
        c, v, _ = (x[0] for x in self.reference([phase.end]))
        f_nom = self.plan_xy[phase.swing]
        stance = g.contacts[phase.swing - 1]
        remaining = phase.end - self.t
        T = best_remaining_time(
            com + vel / w, stance.xy, stance.yaw, c + v / w - f_nom, f_nom, self.swing.s[0, :2],
            self.t - phase.start, remaining, w, self.mpc.reach(g.contacts[phase.swing].side),
            cfg.mpc.swing_speed, cfg.step_timing,
        )
        if abs(T - remaining) > cfg.step_timing.deadband:
            self._retime(T - remaining)

    def _spin_velocity(self) -> np.ndarray:
        """Extra CoM velocity equivalent to the body's angular momentum.

        Stopping a spin L takes a contact moment, which moves the effective ZMP by
        (dL/dt)/(m g) and so costs braking. Over the whole stop this acts on the
        pendulum like a velocity error of omega^2 L / (m g).
        """
        L = self.robot.angular_momentum()[:2]
        L = L * max(0.0, 1.0 - self.cfg.spin_deadband / max(np.linalg.norm(L), 1e-9))
        k = self.cfg.spin_gain * self.mpc.omega**2 / (self.robot.mass * 9.81)
        return k * np.array([L[1], -L[0]])

    def _run_mpc(self, com, vel):
        g = self.gait
        if self.adapts_steps:
            vel = vel + self._spin_velocity()
        if self.cfg.balance == "full":
            self._adapt_timing(com, vel)
        phase = g.phase(self.t)
        swing_xy = self.swing.s[0, :2] if self.swing is not None else None
        sol = self.mpc.solve(self.t, com, vel, self.zmp_cmd, g,
                             lambda s: self.reference(s)[:2], self.plan_xy, swing_xy,
                             self.world_plan)
        self.mpc_solution = sol
        if not sol.ok:
            return
        self.zmp_cmd = sol.zmp[0].copy()
        for i, xy in sol.steps.items():
            if i == phase.swing and phase.end - self.t < self.cfg.lock_time:
                continue
            c = g.contacts[i]
            g.contacts[i] = Footstep(c.side, float(xy[0]), float(xy[1]), c.yaw)

    # ------------------------------------------------------------------ tasks
    def _swing_task(self, phase) -> Task:
        target = self.gait.contacts[phase.swing]
        p, yaw, v, a = self.swing.advance(self.cfg.dt, target.xy, target.yaw)
        p = p + [0, 0, self.ground]
        frame = self.robot.sole(target.side)
        v6 = np.array([v[0], v[1], v[2], 0, 0, v[3]])
        a6 = np.array([a[0], a[1], a[2], 0, 0, a[3]])
        w = self.cfg.w_swing
        return pose_task(frame, p, rotz(yaw), v6, a6, 400.0, 40.0, [w, w, w, w / 2, w / 2, w / 2])

    def _body_tasks(self, acc_xy) -> list[Task]:
        r, cfg = self.robot, self.cfg
        acc_z = 100.0 * (self.ground + self.height - r.com[2]) - 20.0 * r.com_vel[2]
        acc = np.array([acc_xy[0], acc_xy[1], acc_z])
        tasks = [Task(r.J_com, r.com_bias, acc,
                      np.array([cfg.w_com, cfg.w_com, cfg.w_height]))]

        yaw = self.gait.heading(self.t)
        R_ref = rotz(yaw)
        for body, w in ((r.pelvis, cfg.w_pelvis), (r.torso, cfg.w_torso)):
            _, R, J, v, bias = r.frame(body)
            acc = 150.0 * rot_log(R_ref @ R.T) - 24.0 * v[3:]
            tasks.append(Task(J[3:], bias[3:], acc, np.full(3, w)))

        weight = self.posture_weight.copy()
        for side in SIDES:
            if side not in self.hand_refs:
                self.hand_integral[side] = np.zeros(3)
                continue
            p_ref, v_ref, a_ref = self.hand_refs[side]
            p, _, J, v, bias = r.palm(side)
            e = p_ref - p
            # Integral action removes the bias left by unmodelled joint friction.
            integral = self.hand_integral[side] + cfg.hand_ki * cfg.dt * e
            self.hand_integral[side] = np.clip(integral, -15.0, 15.0)
            acc = a_ref + 200.0 * e + 28.0 * (v_ref - v[:3]) + self.hand_integral[side]
            weight[self.arm_joints[side]] = cfg.w_arm_reaching
            tasks.append(Task(J[:3], bias[:3], acc, np.full(3, cfg.w_hand)))

        J = np.zeros((r.nu, r.nv))
        J[:, 6:] = np.eye(r.nu)
        acc = 60.0 * (self.q_ref - r.d.qpos[7:]) - 12.0 * r.d.qvel[6:]
        tasks.append(Task(J, np.zeros(r.nu), acc, weight))
        return tasks

    def upcoming_footholds(self) -> list[tuple]:
        """Footholds not yet reached, as (side, x, y, yaw)."""
        g = self.gait
        first = min(g.feet(self.t).values()) + 2
        if self.swing_index is not None:
            first = self.swing_index
        return [(c.side, c.x, c.y, c.yaw) for c in g.contacts[first:]]

    def heading_error(self) -> float:
        yaw = yaw_of(self.robot.d.xmat[self.robot.pelvis].reshape(3, 3))
        return float(wrap(self.gait.heading(self.t) - yaw))
