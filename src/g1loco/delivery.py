"""Pick up an object, carry it somewhere else and set it down, on foot."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import rot2, rot_exp, rotz
from .hands import GRIP
from .mission import Mission, ReachConfig, body_pose, choose_stance, min_jerk
from .model import SIDES, SIGN, Item, Obstacle
from .planning.footsteps import Load


@dataclass
class DeliveryConfig:
    reach: ReachConfig = None
    grip_height: float = 0.11  # where the hand holds the object, above its underside (m)
    let_go: float = 0.03  # how far the palm moves off the object before the hand retreats
    approach: tuple = (-0.16, 0.04)  # start of the final approach: behind and outside
    lift: float = 0.12
    carry: tuple = (0.24, 0.19, 0.20)  # held object in the pelvis frame while walking
    clearance: float = 0.08  # carry the underside at least this far above both stands (m)
    load_radius: float = 0.12  # room to keep around the object and the hand holding it (m)

    def __post_init__(self):
        self.reach = self.reach or ReachConfig(forward=0.38, lateral=0.15)


@dataclass
class DeliveryResult:
    grasped: bool = False
    delivered: bool = False
    fallen: bool = False
    time: float = 0.0
    side: str = ""
    error: float = np.inf  # horizontal distance to where the object should stand (m)
    tilt: float = np.inf  # degrees
    footsteps: int = 0


class Delivery(Mission):
    """The robot knows roughly where the object and its destination are and sees them with
    its head camera; with ``vision`` it also has to find its own way."""

    def __init__(self, item: Item, destination, obstacles: list[Obstacle] | None = None,
                 config: DeliveryConfig | None = None, **args):
        self.cfg = config or DeliveryConfig()
        self.item, self.destination = item, np.asarray(destination, dtype=float)
        super().__init__([], obstacles, self.cfg.reach, items=[item], hands=True, **args)

    # ------------------------------------------------------------------ helpers
    @property
    def item_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Underside centre and axis of the object, from the simulator."""
        d, b = self.sim.d, self.sim.m.body("item_0").id
        axis = d.xmat[b].reshape(3, 3)[:, 2]
        return d.xpos[b] - axis * self.item.height / 2, axis.copy()

    def _see(self, point) -> np.ndarray:
        return np.mean([self.sim.locate(point) for _ in range(10)], axis=0)

    def _grip(self, side) -> np.ndarray:
        r = self.sim.robot
        return r.frame(r.hand[side], GRIP[side])[0]

    def _glide(self, side, goal, duration, upright: bool = False) -> bool:
        """Move the grip point along a straight minimum-jerk path."""
        sim, refs = self.sim, self.sim.ctrl.hand_refs
        start = refs[side][0] if side in refs else self._grip(side)
        delta, t0 = np.asarray(goal) - start, sim.time
        while (t := sim.time - t0) < duration:
            s, ds, dds = min_jerk(t / duration)
            refs[side] = (start + s * delta, ds * delta / duration, dds * delta / duration**2)
            if upright:
                self._straighten(side)
            if not sim.step():
                return False
        refs[side] = (np.asarray(goal), np.zeros(3), np.zeros(3))
        return True

    def _go(self, point, hands=SIDES) -> tuple[bool, str]:
        """Walk to a stance from which ``point`` is in reach."""
        sim = self.sim
        self._look()
        choice = choose_stance(self.planner, body_pose(sim), sim.locate(point), self.reach,
                               hands=hands)
        if choice is None:
            return False, ""
        self.steps += len(choice[2].steps)
        if self.vision:
            return self._explore(choice, point, hands=hands)
        return self._walk(choice[2]), choice[0]

    # ----------------------------------------------------------------- mission
    def run(self, verbose: bool = False) -> DeliveryResult:
        self.steps, cfg = 0, self.cfg
        out = DeliveryResult()
        say = print if verbose else (lambda *_: None)
        ok = self.sim.run(0.5)
        self.sim.note("Walking to the object")
        if ok:
            ok, out.side = self._go(self.item_pose[0])
            say(f"[{self.sim.time:5.1f}s] at the object, {out.side} hand")
        if ok:
            self.sim.note(f"Picking it up with the {out.side} hand")
            self.carry_height = self._see(self.item_pose[0])[2] + cfg.clearance + cfg.grip_height
            self.carry_height = max(self.carry_height, self._see(self.destination)[2]
                                    + cfg.clearance + cfg.grip_height)
            ok = self._pick(out.side)
            out.grasped = bool(ok and self._holding(out.side))
            say(f"[{self.sim.time:5.1f}s] {'picked it up' if out.grasped else 'missed it'}")
        if out.grasped:
            self.sim.note("Carrying it to the other stand")
            ok, walked = self._carry(out.side)
            say(f"[{self.sim.time:5.1f}s] at the destination")
            if ok and walked and self._holding(out.side):
                self.sim.note("Turning it upright and setting it down")
                ok = self._place(out.side) and self.sim.run(1.0)
                where, axis = self.item_pose
                out.error = float(np.linalg.norm(where[:2] - self.destination[:2]))
                out.tilt = float(np.degrees(np.arccos(np.clip(axis[2], -1, 1))))
                out.delivered = bool(ok and out.error < 0.05 and out.tilt < 5.0
                                     and abs(where[2] - self.destination[2]) < 0.01)
                say(f"[{self.sim.time:5.1f}s] set down {100 * out.error:.1f} cm off")
        out.fallen, out.time, out.footsteps = self.sim.fallen, self.sim.time, self.steps
        return out

    def _holding(self, side) -> bool:
        """The fingers were stopped by something, instead of closing on nothing."""
        return self.sim.hands.aperture(self.sim.d, side) > 0.15

    def _pick(self, side) -> bool:
        sim, cfg, ctrl = self.sim, self.cfg, self.sim.ctrl
        yaw = body_pose(sim)[2]
        ahead = np.append(rot2(yaw) @ [cfg.approach[0], SIGN[side] * cfg.approach[1]], 0.0)
        ctrl.hand_point[side], ctrl.hand_rot[side] = GRIP[side], rotz(yaw)
        goal = self._see(self.item_pose[0]) + [0, 0, cfg.grip_height]
        up = np.array([0.0, 0.0, cfg.lift])
        if not (self._glide(side, goal + ahead, 1.4) and self._glide(side, goal, 1.0)
                and sim.run(0.2)):
            return False
        sim.hands.close(side)
        return (sim.run(0.8) and self._glide(side, goal + up, 0.8)
                and self._glide(side, goal + up + ahead, 0.8)  # clear of the stand's edge
                and self._glide(side, self._carry_point(side), 0.8) and self._hold_arm(side))

    def _carry_point(self, side) -> np.ndarray:
        x, y, z = self.cfg.carry
        r = self.sim.robot
        px, py, yaw = body_pose(self.sim)
        xy = np.array([px, py]) + rot2(yaw) @ [x, SIGN[side] * y]
        return np.append(xy, max(r.d.xpos[r.pelvis][2] + z, self.carry_height))

    def _hold_arm(self, side) -> bool:
        """Freeze the arm as it is, so that the object travels with the body."""
        if not self.sim.run(0.3):
            return False
        self.sim.ctrl.hold(side)
        return self.sim.run(0.5)

    def _carry(self, side, tries: int = 3) -> tuple[bool, str]:
        """Walk to the destination; if the load is in the way, hold it higher and look again."""
        for k in range(tries):
            if k and not self._raise(side, 0.05):
                break
            self.planner.load = self._load(side)
            ok, walked = self._go(self.destination, hands=(side,))
            if walked or self.sim.fallen:
                return ok, walked
        return False, ""

    def _raise(self, side, by: float) -> bool:
        ctrl, r = self.sim.ctrl, self.sim.robot
        goal = self._grip(side) + [0.0, 0.0, by]
        ctrl.release(side)
        ctrl.hand_rot[side] = r.frame(r.hand[side])[1].copy()
        return self._glide(side, goal, 0.8) and self._hold_arm(side)

    def _load(self, side) -> Load:
        """The object as it really hangs in the hand, for the footstep planner."""
        x, y, yaw = body_pose(self.sim)
        grip = self._grip(side)
        ahead = rot2(yaw).T @ (grip[:2] - [x, y])
        return Load(*map(float, ahead), self.cfg.load_radius,
                    float(grip[2]) - self.cfg.grip_height - 0.03)

    def _straighten(self, side, rate: float = 3.0) -> None:
        """Keep turning the hand so that the object in it ends up upright, as the camera sees it."""
        sim, rot = self.sim, self.sim.ctrl.hand_rot
        base, axis = self.item_pose
        axis = sim.locate(base + 0.1 * axis) - sim.locate(base)
        error = np.cross(axis / np.linalg.norm(axis), [0.0, 0.0, 1.0])
        rot[side] = rot_exp(rate * sim.scene.timestep * error) @ rot[side]

    def _place(self, side) -> bool:
        sim, cfg, ctrl = self.sim, self.cfg, self.sim.ctrl
        yaw = body_pose(sim)[2]
        ctrl.release(side)
        ctrl.hand_rot[side] = rotz(yaw)
        goal = self._see(self.destination)
        above = goal + [0, 0, cfg.lift + cfg.grip_height]
        raised = np.append(self._grip(side)[:2], above[2])
        if not (self._glide(side, raised, 0.8) and self._glide(side, above, 1.0)):
            return False
        # The object shifted and turned a little in the hand: bring the object upright, not the
        # hand, and aim its underside.
        for height, duration in ((cfg.lift, 1.2), (cfg.lift, 0.4), (0.02, 1.2), (-0.004, 0.6)):
            if not self._holding(side):  # it slipped out: do not reach for where it went
                break
            offset = self._grip(side) - self._see(self.item_pose[0])
            if not self._glide(side, goal + offset + [0, 0, height], duration, upright=True):
                return False
        if not sim.run(0.2):
            return False
        # Let go without a push: the arm still leans on the object, so aim for where the hand
        # is, and take the palm off sideways before pulling the fingers back past it.
        sim.hands.open(side)
        ctrl.hand_refs[side] = (self._grip(side), np.zeros(3), np.zeros(3))
        aside, back = (np.append(rot2(yaw) @ [x, SIGN[side] * y], 0.0)
                       for x, y in ((0.0, cfg.let_go), cfg.approach))
        if not (sim.run(0.5) and self._glide(side, ctrl.hand_refs[side][0] + aside, 0.5)
                and self._glide(side, ctrl.hand_refs[side][0] + back, 1.0)):
            return False
        ctrl.q_ref[:] = sim.robot.q_stand
        ctrl.hand_refs.pop(side)
        ctrl.hand_rot.pop(side)
        return True

