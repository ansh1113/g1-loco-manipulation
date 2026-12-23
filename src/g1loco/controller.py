"""The loco-manipulation controller: footsteps in, 29 joint torques out.

    footsteps -> gait schedule -> Kajita preview (reference CoM)
              -> MPC (ZMP + footstep feedback, 100 Hz) -> whole-body QP (500 Hz) -> torques
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .control.wbc import Task, WBCConfig, WBCResult, WholeBodyController, pose_task
from .geometry import (
    convex_hull,
    on_slope,
    polygon_margin,
    rect,
    rot2,
    rot_log,
    rotz,
    wrap,
    yaw_of,
)
from .model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH, HAND_OFFSET, SIDES, Obstacle, Robot
from .perception import HeightMap
from .realism import MotorCommand
from .walking.gait import Footstep, Gait, GaitTiming
from .walking.mpc import MPCConfig, WalkingMPC
from .walking.preview import PreviewController
from .walking.softness import SoftnessSense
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
    edge_clearance: float = 0.015  # height above an edge before the foot moves over it (m)
    step_over: float = 0.05  # extra lift above a low obstacle the foot passes near (m)
    ankle_reserve: float = 0.15  # bend kept free in the ankle of the lifted foot (rad)
    max_tilt: float = 0.6
    max_lift: float = 0.11  # height of what the swing foot may step over (m)
    max_rise: float = 0.09  # height difference between consecutive footholds (m)
    max_correction: float = 0.05  # how fast the walk returns to the plan (m per step)
    lock_time: float = 0.05  # foothold frozen this long before touchdown
    motor_damping: float = 1.5  # N m s/rad, closed inside the drives (only with a Reality)
    contact_force: float = 25.0  # touchdown detection (N)
    contact_doubt: float = 0.0  # N/m, extra force needed while the foot seems off the ground
    wait_for_contact: float = 0.0  # keep standing up to this long for a late foot (s)
    preview_kp: float = 25.0  # CoM feedback used by the "preview" baseline
    preview_kd: float = 10.0
    w_com: float = 820.0  # horizontal: must dominate the swing leg's reaction
    w_height: float = 230.0
    crouch: float = 0.45  # hip and ankle pitch of the standing posture (rad)
    w_swing: float = 29.0
    w_pelvis: float = 2.8
    w_torso: float = 0.52
    w_hand: float = 20.0
    w_hand_level: float = 5.0  # orientation of a hand that holds something
    w_arm_reaching: float = 0.02  # posture weight of an arm that has a hand task
    hand_ki: float = 400.0
    hold_ki: float = 150.0  # the same for the joints of an arm that carries something
    accept_offset: float = 0.08  # m off plan that is never worth extra steps
    accept_stopping: float = 0.20  # the same when the last step is next: it is braking already
    max_extra_steps: int = 12  # added to one plan while returning to it after a stumble
    learn_time: float = 0.0  # s, time constant for learning a balance offset (0 = off)
    spin_gain: float = 1.0  # share of the angular momentum the step planner accounts for
    spin_deadband: float = 0.7  # normal walking stays below this (N m s)

    @staticmethod
    def robust(terrain: bool = False) -> ControllerConfig:
        """Gentler settings for delayed, noisy feedback on an uncertain robot, and slower
        steps on ``terrain``."""
        timing = GaitTiming(0.50, 0.12) if terrain else GaitTiming()
        return ControllerConfig(
            timing=timing,
            wait_for_contact=0.08, contact_force=50.0, contact_doubt=8000.0, learn_time=1.0,
            mpc=MPCConfig(zmp_inset=0.012),  # tipping inwards is easy to catch, outwards is not
            wbc=WBCConfig(sole_use=(0.9, 0.85)))


class LocoManipController:
    def __init__(self, robot: Robot, config: ControllerConfig | None = None,
                 obstacles: list[Obstacle] | None = None):
        self.robot = robot
        self.cfg = config or ControllerConfig()
        self.wbc = WholeBodyController(robot, self.cfg.wbc)
        self.obstacles = obstacles or []
        self.hand_refs: dict[str, tuple] = {}  # side -> (position, velocity, acceleration)
        self.hand_rot: dict[str, np.ndarray] = {}  # side -> hand orientation (optional)
        self.hand_point = {s: HAND_OFFSET.copy() for s in SIDES}  # what hand_refs refer to
        self.hand_integral = {s: np.zeros(3) for s in SIDES}
        self.holding: set[str] = set()  # arms that keep their pose under an unknown load
        self.hold_integral = np.zeros(robot.nu)
        self.effort = np.zeros(robot.nu)  # joint accelerations asked for lately, on average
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
        large = robot.tau_max > 30
        self.motor_damping = np.where(large, 1.0, 0.3) * self.cfg.motor_damping
        self.terrain: HeightMap | None = None  # None: flat floor
        self._tilt = 0.0, 0.0  # of the lifted foot, and its rate
        self._regions: dict = {}  # contact -> (what it was made for, boxes to land in)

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
        self.offsets = {s: np.zeros(2) for s in SIDES}  # learned while standing on that foot
        self.stance = SIDES
        self.softness = SoftnessSense()
        self.foot_force = {}
        self.expected_vel = None
        self.follow([])

    def follow(self, steps: list[Footstep]) -> None:
        """Start executing a footstep sequence from the current stance."""
        r = self.robot
        feet = {}
        for s in SIDES:
            p, R, *_ = r.sole(s)
            feet[s] = self._footstep(s, p[:2], yaw_of(R), self.ground)
        steps = [replace(s) for s in steps]
        self.gait = Gait(feet, steps, self.cfg.timing, self.t)
        self.world_plan = [c.xy.copy() for c in self.gait.contacts]
        self.plan_xy = [p.copy() for p in self.world_plan]
        self.extra_steps = 0
        self.landed = 0  # index of the newest foothold
        self._regions = {}
        self.swing = self.swing_index = None
        self._plan_reference()

    def replan(self, steps: list[Footstep]) -> None:
        """Swap all steps after the foot now in the air (or last landed) for new ones."""
        g, k = self.gait, self.committed
        g.truncate(k)
        g.extend([replace(s) for s in steps])
        self.extra_steps = 0
        new = [np.array([s.x, s.y]) for s in steps]
        self.world_plan = self.world_plan[: k + 1] + [p.copy() for p in new]
        self.plan_xy = self.plan_xy[: k + 1] + new
        self._plan_reference()

    @property
    def committed(self) -> int:
        """Index of the foothold that is being stepped to, or was reached last."""
        return max(self.gait.feet(self.t).values())

    def _footstep(self, side, xy, yaw, z, slope=(0.0, 0.0)) -> Footstep:
        """A foothold on the mapped ground, or at ``z`` and ``slope`` without a (usable) map."""
        if self.terrain is not None:
            ok, height, tilt = self.terrain.surface(xy[0], xy[1], yaw)
            z, slope = (height, tilt) if ok else (z, slope)
        return Footstep(side, float(xy[0]), float(xy[1]), yaw, z, slope)

    def refresh_terrain(self) -> None:
        """The map changed: update the height of the footholds ahead."""
        g = self.gait
        for i in range(self.committed, len(g.contacts)):
            if i == self.swing_index and g.phase(self.t).end - self.t < 0.15:
                continue
            c = g.contacts[i]
            g.contacts[i] = self._footstep(c.side, c.xy, c.yaw, c.z, c.slope)

    @property
    def foot_ground(self) -> dict[str, float] | None:
        """Height of each foot when it stands: the mapped ground, less what it sinks in. Without
        the latter the state estimate would climb with every step on soft ground."""
        if self.terrain is None:
            return None
        g = self.gait
        return {g.contacts[i].side: g.contacts[i].z - self.softness.sink(
            self.foot_force.get(g.contacts[i].side, 0.0), last=i >= self.landed)
            for i in g.feet(self.t).values()}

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
        stopping = i == len(g.contacts) - 2
        if size < (self.cfg.accept_stopping if stopping else self.cfg.accept_offset):
            missing = 0
        if missing > 0 and self.extra_steps + missing > self.cfg.max_extra_steps:
            # Something keeps pushing it off this plan. Stop here and let the caller replan.
            for j in range(i + 1, len(g.contacts)):
                self.world_plan[j] = self.world_plan[j] + offset
            missing = 0
        self.extra_steps += max(missing, 0)
        if missing > 0:
            extra = []
            for _ in range(missing):
                src = len(self.world_plan) - 2
                c = g.contacts[src]
                self.world_plan.append(self.world_plan[src].copy())
                self.plan_xy.append(self.world_plan[src].copy())
                extra.append(self._footstep(c.side, self.world_plan[src], c.yaw, c.z, c.slope))
                g.contacts.append(extra[-1])
            del g.contacts[-missing:]
            g.extend(extra)
        for j in range(i + 1, len(g.contacts)):
            left = max(0.0, 1.0 - self.cfg.max_correction * (j - i) / max(size, 1e-9))
            self.plan_xy[j] = self.world_plan[j] + left * offset
            c = g.contacts[j]
            g.contacts[j] = self._footstep(c.side, self.plan_xy[j], c.yaw, c.z, c.slope)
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
        self.foot_force = foot_force
        phase = self._update_phase(foot_force)
        self._feel_ground(phase, foot_force)
        com, vel = r.com[:2], r.com_vel[:2]
        self._learn_offset(vel)

        if cfg.balance == "preview":
            c, v, a = (x[0] for x in self.reference([self.t]))
            acc_xy = a + cfg.preview_kp * (c - com) + cfg.preview_kd * (v - vel)
            self.zmp_cmd = com - acc_xy * self.height / 9.81
        else:
            if self.tick % cfg.mpc_every == 0:
                self._run_mpc(com + self.balance_offset, vel)
            acc_xy = self.mpc.omega**2 * (com - self.zmp_cmd)

        tasks = self._body_tasks(acc_xy)
        if phase.kind == "single":
            stance = [self.gait.contacts[phase.swing - 1].side]
            tasks.append(self._swing_task(phase))
        else:
            stance = list(SIDES)
        self.stance = stance
        slopes = {self.gait.contacts[i].side: self.gait.contacts[i].slope
                  for i in self.gait.feet(self.t).values()}
        result = self.wbc.solve(stance, tasks, slopes)
        expected = r.J_com @ result.qdd + r.com_bias
        self.expected_vel = vel + expected[:2] * cfg.dt
        self.effort += cfg.dt / 0.1 * (result.qdd[6:] - self.effort)
        self.t += cfg.dt
        self.tick += 1
        return result

    def _feel_ground(self, phase, foot_force) -> None:
        """Judge the ground under a new foot while the weight moves onto it."""
        new = self.committed
        if self.terrain is None or new < 2:
            return
        if phase.swing is not None:
            c = self.gait.contacts[new - 1]
            if self.t - phase.start > 0.02 and foot_force[c.side] > 150.0:
                self.softness.tilts(self.robot.sole(c.side)[1][:, 2],
                                    on_slope(c.yaw, c.slope)[:, 2])
        elif self.t - phase.start < 0.2:  # after that it is not a weight shift any more
            side, other = (self.gait.contacts[i].side for i in (new, new - 1))
            r = self.robot
            self.softness.feel(self.t - phase.start,
                               r.sole(other)[0][2] - r.sole(side)[0][2],
                               foot_force[side], foot_force[other])
        self.wbc.share = self.mpc.share = self.softness.share
        self.mpc.soft = self.softness.soft

    def _update_phase(self, foot_force):
        """Advance the contact schedule, using sensed touchdown for early contact."""
        g = self.gait
        phase = g.phase(self.t)
        if self.swing_index is not None:
            side = g.contacts[self.swing_index].side
            gap = self.robot.sole(side)[0][2] - g.contacts[self.swing_index].z - 0.005
            needed = self.cfg.contact_force + self.cfg.contact_doubt * max(0.0, gap)
            landed = foot_force[side] > needed
            early = (phase.swing == self.swing_index and phase.blend(self.t) > 0.75 and landed)
            if early:
                self._retime(self.t - phase.end)
                phase = g.phase(self.t)
            elif (phase.swing == self.swing_index and phase.end - self.t <= self.cfg.dt * 1.5
                  and not landed
                  and self.overtime < self.cfg.wait_for_contact):
                self.overtime += self.cfg.dt
                self._retime(self.cfg.dt)
                phase = g.phase(self.t)
            if phase.swing != self.swing_index:  # touchdown: record where it really landed
                p, R, *_ = self.robot.sole(side)
                g.contacts[self.swing_index] = self._footstep(
                    side, p[:2], yaw_of(R), g.contacts[self.swing_index].z,
                    g.contacts[self.swing_index].slope)
                landed, self.swing, self.swing_index = self.swing_index, None, None
                self.landed = landed
                a, b = (g.contacts[i] for i in (landed - 1, landed))
                rise = b.z - a.z - (b.xy - a.xy) @ a.slope  # out of the plane of the other foot
                self.softness.start(new=self.terrain is not None and bool(
                    abs(rise) > 0.015 or np.hypot(*np.subtract(b.slope, a.slope)) > 0.05))
                if self.adapts_steps:
                    self._recover_plan(landed)
                    phase = g.phase(self.t)
        if phase.swing is not None and self.swing_index is None:
            side = g.contacts[phase.swing].side
            p, R, *_ = self.robot.sole(side)
            top = max(p[2], g.contacts[phase.swing].z)
            self.swing = SwingFoot(p[:2], yaw_of(R), p[2], phase.end - self.t,
                                   top + self.cfg.swing_height)
            self.swing_index = phase.swing
            self.overtime, self._tilt = 0.0, (0.0, 0.0)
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
            cfg.mpc.swing_speed, cfg.step_timing, self.softness.share,
        )
        if abs(T - remaining) > cfg.step_timing.deadband:
            self._retime(T - remaining)

    def hold(self, side: str) -> None:
        """Stop guiding a hand and keep its arm as it is, with whatever it carries.

        In a steady pose, every acceleration still asked for is really the weight of something
        the model does not know about. Keep it, or the arm would sag by several centimetres.
        """
        joints = self.arm_joints[side]
        self.q_ref[joints] = self.robot.d.qpos[7:][joints]
        self.hold_integral[joints] = self.effort[joints]
        self.holding.add(side)
        self.hand_refs.pop(side, None)
        self.hand_rot.pop(side, None)

    def release(self, side: str) -> None:
        self.holding.discard(side)
        self.hold_integral[self.arm_joints[side]] = 0.0

    def _learn_offset(self, vel) -> None:
        """Learn a steady balance error (wrong masses, weak motors, sensor offsets).

        A centre of mass that is really ``d`` away from where the model puts it adds an
        acceleration ``omega^2 d`` that the whole-body controller did not expect.
        """
        if self.cfg.learn_time <= 0.0 or self.expected_vel is None:
            return
        surprise = (vel - self.expected_vel) / (self.cfg.dt * self.mpc.omega**2)
        rate = self.cfg.dt / self.cfg.learn_time
        for s in self.stance:  # each leg has its own weak motors and sensor offsets
            change = rate * (np.clip(surprise, -1.0, 1.0) - self.offsets[s])
            self.offsets[s] = np.clip(self.offsets[s] + change, -0.03, 0.03)

    @property
    def balance_offset(self) -> np.ndarray:
        return np.mean([self.offsets[s] for s in self.stance], axis=0)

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
                             self.world_plan,
                             None if self.terrain is None else self._landing_options)
        self.mpc_solution = sol
        if not sol.ok:
            return
        self.zmp_cmd = sol.zmp[0].copy()
        for i, xy in sol.steps.items():
            if i == phase.swing and phase.end - self.t < self.cfg.lock_time:
                continue
            c = g.contacts[i]
            g.contacts[i] = self._footstep(c.side, xy, c.yaw, c.z, c.slope)

    def _landing_options(self, i: int, xy) -> dict:
        """Where contact ``i`` could land instead, if not at ``xy``: boxes on any surface
        nearby that is within a step's height of the foot before."""
        c, level = self.gait.contacts[i], self.gait.contacts[i - 1].z
        ok, z = self.terrain.foothold(*xy, c.yaw)
        if ok and abs(z - level) <= self.cfg.max_rise:
            return {}
        axes, centre = rot2(c.yaw).T, self.plan_xy[i]
        away = np.asarray(xy) - centre
        if np.abs(away).max() > 0.3:  # after a shove: look around the spot that is needed now
            centre = centre + 0.2 * np.round(away / 0.2)
        key = (self.terrain.version, c.yaw, level, *centre)
        if i not in self._regions or self._regions[i][0] != key:
            self._regions[i] = key, self.terrain.safe_regions(
                *centre, c.yaw, level, self.cfg.max_rise)
        local = axes @ (np.asarray(xy) - centre)
        boxes = np.array(self._regions[i][1]).reshape(-1, 2, 2)
        away = np.linalg.norm(local - np.clip(local, boxes[:, :, 0], boxes[:, :, 1]), axis=1)
        return {int(k): [(axis, axis @ centre + low, axis @ centre + high)
                         for axis, (low, high) in zip(axes, boxes[k], strict=True)]
                for k in np.argsort(away)[: self.cfg.mpc.ways]}

    def motor_command(self, result: WBCResult) -> MotorCommand:
        """Torques, plus light damping around the joint speeds the optimiser expects."""
        speed = self.robot.d.qvel[6:] + result.qdd[6:] * self.cfg.dt
        return MotorCommand(result.tau, self.robot.d.qpos[7:].copy(), speed,
                            np.zeros(self.robot.nu), self.motor_damping)

    # ------------------------------------------------------------------ tasks
    def _step_over(self, start, end, target, margin: bool = True) -> float:
        """Height of what lies under the sole on its way. Something tall, like a table that the
        foot brushes past, is no reason to kick up: the foot can only step over low things."""
        level = max(target.z, self.gait.contacts[self.swing_index - 1].z)
        return min(self.terrain.highest(start, end, target.yaw, margin, target.slope),
                   level + self.cfg.max_lift)

    def _clearance_height(self, start, target) -> float:
        """Swing apex that clears every low obstacle near the remaining foot path."""
        if self.terrain is not None:
            return max(self._step_over(start, target.xy, target), target.z) + self.cfg.swing_height
        height = target.z + self.cfg.swing_height
        path = target.xy - start
        for ob in self.mpc.obstacles:
            if ob.blocks_body:
                continue
            away = np.array([ob.x, ob.y]) - start
            s = np.clip(away @ path / max(path @ path, 1e-9), 0.0, 1.0)
            if np.linalg.norm(away - s * path) < ob.radius + FOOT_HALF_LENGTH + 0.02:
                height = max(height, ob.height + self.cfg.step_over)
        return height

    def _swing_task(self, phase) -> Task:
        target = self.gait.contacts[phase.swing]
        self.swing.lift(self._clearance_height(self.swing.s[0, :2], target))
        goal, floor = target.xy, -np.inf
        if self.terrain is not None:
            here = self.swing.s[0, :2].copy()
            z = self.swing.z[0] - self.cfg.edge_clearance
            if target.z > self.swing.start_z + 0.01 or z < self.swing.height - 0.05:
                rising = self.swing.t < 0.5 * self.swing.duration
                if rising:  # wait beside a riser until the sole is above it
                    goal = here + (goal - here) * self.terrain.way_clear(
                        here, goal, target.yaw, z, target.slope)
                else:  # do not sink before the heel has passed an edge
                    # The foot trails its reference by a few centimetres, so look below both.
                    # Safety margins are for choosing the spot. Here they would only leave the
                    # foot hovering over it while the balance runs away.
                    foot = self.robot.sole(target.side)[0][:2]
                    under = self._step_over(foot, here, target, margin=False)
                    if under > target.z + 0.015:
                        floor = under + self.cfg.edge_clearance
        p, yaw, v, a = self.swing.advance(self.cfg.dt, goal, target.yaw, target.z, floor)
        frame = self.robot.sole(target.side)
        high = self.swing.height - self.swing.start_z > self.cfg.swing_height + 0.02
        # From the slope the foot stood on to the one it steps on.
        old, new = (np.array(self.gait.contacts[k].slope) for k in (phase.swing - 2, phase.swing))
        s = np.clip((self.swing.t / self.swing.duration - 0.1) / 0.6, 0.0, 1.0)
        slope = old + (3 * s**2 - 2 * s**3) * (new - old)
        turn = 6 * (s - s**2) / (0.6 * self.swing.duration) * (new - old)
        tilt, rate = self._toes_down(target.side, p, slope) if high else (0.0, 0.0)
        v6 = np.array([v[0], v[1], v[2], turn[1] - np.sin(yaw) * rate,
                       np.cos(yaw) * rate - turn[0], v[3]])
        a6 = np.array([a[0], a[1], a[2], 0, 0, a[3]])
        w = self.cfg.w_swing
        R_ref = (on_slope(yaw, slope) if slope.any() else rotz(yaw)) @ np.array(
            [[np.cos(tilt), 0.0, np.sin(tilt)], [0.0, 1.0, 0.0],
             [-np.sin(tilt), 0.0, np.cos(tilt)]])
        return pose_task(frame, p, R_ref, v6, a6, 400.0, 40.0, [w, w, w, w / 2, w / 2, w / 2])

    def _toes_down(self, side: str, position, slope) -> tuple[float, float]:
        """Tilt of the lifted foot against the ``slope`` it should have, and the rate of the
        tilt, that keep the ankle off its end stop.

        A foot behind the body cannot rise far while it stays level: the ankle runs out of
        bend, and the foot would cross obstacles much lower than planned. People let the toes
        hang. The tilt fades by itself as the leg swings forward. Ordinary steps do not need it.
        """
        r, k = self.robot, self.robot.joint_names.index(f"{side}_ankle_pitch_joint")
        hip, knee, ankle = (r.d.body(f"{side}_{n}_link").xpos
                            for n in ("hip_pitch", "knee", "ankle_pitch"))
        thigh, shank = np.linalg.norm(knee - hip), np.linalg.norm(ankle - knee)
        sole, R = r.sole(side)[:2]
        ahead = R[:2, 0] / np.linalg.norm(R[:2, 0])

        def lean(foot) -> float:
            """How far the shank leans forward with the ankle at this position."""
            up = hip - foot
            reach = np.clip(np.linalg.norm(up), abs(thigh - shank) + 1e-3, thigh + shank - 1e-3)
            bend = (shank**2 + reach**2 - thigh**2) / (2 * shank * reach)
            return np.arctan2(up[:2] @ ahead, up[2]) + np.arccos(np.clip(bend, -1.0, 1.0))

        level = r.d.qpos[7 + k] - np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))  # bend if level now
        level -= lean(ankle + position - sole) - lean(ankle)  # and at the wanted position
        level -= np.arctan(slope @ ahead)
        tilt = float(np.clip(r.q_min[k] + self.cfg.ankle_reserve - level, 0.0, self.cfg.max_tilt))
        rate = np.clip((tilt - self._tilt[0]) / self.cfg.dt, -8.0, 8.0)
        self._tilt = tilt, 0.8 * self._tilt[1] + 0.2 * float(rate)
        return self._tilt

    def _body_tasks(self, acc_xy) -> list[Task]:
        r, cfg = self.robot, self.cfg
        z, vz, az = self.gait.ground(self.t)
        acc_z = az + 100.0 * (z + self.height - r.com[2]) + 20.0 * (vz - r.com_vel[2])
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
            p, R, J, v, bias = r.frame(r.hand[side], self.hand_point[side])
            e = p_ref - p
            # Integral action removes the bias left by unmodelled joint friction.
            integral = self.hand_integral[side] + cfg.hand_ki * cfg.dt * e
            self.hand_integral[side] = np.clip(integral, -15.0, 15.0)
            acc = a_ref + 200.0 * e + 28.0 * (v_ref - v[:3]) + self.hand_integral[side]
            weight[self.arm_joints[side]] = cfg.w_arm_reaching
            tasks.append(Task(J[:3], bias[:3], acc, np.full(3, cfg.w_hand)))
            if side in self.hand_rot:
                acc = 150.0 * rot_log(self.hand_rot[side] @ R.T) - 24.0 * v[3:]
                tasks.append(Task(J[3:], bias[3:], acc, np.full(3, cfg.w_hand_level)))

        J = np.zeros((r.nu, r.nv))
        J[:, 6:] = np.eye(r.nu)
        error = self.q_ref - r.d.qpos[7:]
        for side in self.holding:
            j = self.arm_joints[side]
            self.hold_integral[j] = np.clip(
                self.hold_integral[j] + cfg.hold_ki * cfg.dt * error[j], -200.0, 200.0)
        acc = 60.0 * error - 12.0 * r.d.qvel[6:] + self.hold_integral
        tasks.append(Task(J, np.zeros(r.nu), acc, weight))
        return tasks

    def upcoming_footholds(self) -> list[tuple]:
        """Footholds not yet reached, as (side, x, y, yaw, ground height)."""
        g = self.gait
        first = min(g.feet(self.t).values()) + 2
        if self.swing_index is not None:
            first = self.swing_index
        return [(c.side, c.x, c.y, c.yaw, c.z, c.slope) for c in g.contacts[first:]]

    def heading_error(self) -> float:
        yaw = yaw_of(self.robot.d.xmat[self.robot.pelvis].reshape(3, 3))
        return float(wrap(self.gait.heading(self.t) - yaw))
