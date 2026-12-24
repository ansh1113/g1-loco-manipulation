"""MuJoCo model of the G1 plus the rigid-body quantities the controllers need."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .geometry import cross

ASSETS = Path(__file__).parent / "assets"
G1_XML = ASSETS / "unitree_g1" / "g1.xml"
G1_HANDS_XML = ASSETS / "unitree_g1" / "g1_with_hands.xml"  # Dex3 three-finger hands

SIDES = ("left", "right")
SIGN = {"left": 1.0, "right": -1.0}

# Sole geometry, read off the four contact spheres on each ankle_roll_link.
SOLE_OFFSET = np.array([0.035, 0.0, -0.035])  # sole centre in the ankle_roll frame
FOOT_HALF_LENGTH = 0.085
FOOT_HALF_WIDTH = 0.025  # heel spheres sit at +-25 mm, toe spheres at +-30 mm
SOLE_THICKNESS = 0.012
SOLE_RECESS = 0.001
HAND_OFFSET = np.array([0.11, 0.0, 0.0])  # palm centre in the wrist_yaw frame
STRAIGHTEST_KNEE = 0.15  # rad, the controller never straightens a leg further
NOMINAL_STANCE_WIDTH = 0.22


@dataclass(frozen=True)
class Obstacle:
    """Vertical cylinder. Tall ones block the body, low ones only the feet."""

    x: float
    y: float
    radius: float
    height: float = 0.08

    @property
    def blocks_body(self) -> bool:
        return self.height > 0.30


@dataclass(frozen=True)
class Block:
    """Axis-aligned box with a flat top to step on (stairs, slabs, pavement)."""

    x: float
    y: float
    half_x: float
    half_y: float
    height: float


@dataclass(frozen=True)
class Ramp:
    """Sloping surface: its height goes from ``low`` at the near end to ``high`` at the far end
    (along x). Either may be the larger one."""

    x: float
    y: float
    half_x: float
    half_y: float
    low: float
    high: float

    @property
    def angle(self) -> float:
        return float(np.arctan2(self.high - self.low, 2 * self.half_x))

    def height_at(self, x):
        return self.low + (self.high - self.low) * (np.asarray(x) - self.x + self.half_x) / (
            2 * self.half_x)


@dataclass(frozen=True)
class SoftGround:
    """Patch that gives way like turf or a gym mat, down to the hard floor. ``stiffness`` in N/m
    under a whole foot."""

    x: float
    y: float
    half_x: float
    half_y: float
    height: float = 0.04
    stiffness: float = 20_000.0


@dataclass(frozen=True)
class Stone:
    """Loose flat pebble that slides, rolls and tips when stepped on."""

    x: float
    y: float
    size: tuple  # half axes (m)
    yaw: float = 0.0


@dataclass(frozen=True)
class Item:
    """Loose upright cylinder to pick up, such as a can or a bottle. ``z`` is its underside."""

    x: float
    y: float
    z: float
    radius: float = 0.033
    height: float = 0.18
    mass: float = 0.4


@dataclass
class Scene:
    obstacles: list[Obstacle] = field(default_factory=list)
    targets: list[np.ndarray] = field(default_factory=list)  # reach targets (visual only)
    timestep: float = 0.002
    blocks: list[Block] = field(default_factory=list)
    items: list[Item] = field(default_factory=list)
    hands: bool = False  # Dex3 hands instead of the rubber ones
    ramps: list[Ramp] = field(default_factory=list)
    soft: list[SoftGround] = field(default_factory=list)
    stones: list[Stone] = field(default_factory=list)


def build_model(scene: Scene | None = None, controlled: bool = False) -> mujoco.MjModel:
    """Compile the G1 with torque actuators into a scene.

    ``controlled`` gives the model that the whole-body controller works with: 29 joints, the
    fingers (which have their own controller) rigid, and no loose objects.
    """
    scene = scene or Scene()
    spec = mujoco.MjSpec.from_file(str(G1_HANDS_XML if scene.hands else G1_XML))
    if controlled:
        for act in [a for a in spec.actuators if "_hand_" in a.target]:
            spec.delete(act)
        for joint in [j for j in spec.joints if "_hand_" in j.name]:
            spec.delete(joint)
    spec.option.timestep = scene.timestep
    if scene.items or scene.ramps:
        # MuJoCo's default friction is soft enough for a held object to creep out of a firm
        # grip, and for the standing foot to slide down a ramp at 12 mm/s that any dry sole
        # would hold on to. These are its recommended settings for grasping.
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10.0
    for act in spec.actuators:
        act.set_to_motor()
        act.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    for key in list(spec.keys):
        spec.delete(key)
    for side in SIDES:
        # The original foot touches the ground with four corner points only, so a step edge
        # just inside the toes finds nothing to press on and the foot tips over it. Fill in
        # the sole, a little higher than the points: they still carry the foot on flat ground.
        foot = spec.body(f"{side}_ankle_roll_link")
        foot.add_geom(
            name=f"{side}_sole", type=mujoco.mjtGeom.mjGEOM_BOX, mass=0.0, group=3,
            size=[FOOT_HALF_LENGTH, FOOT_HALF_WIDTH, SOLE_THICKNESS / 2],
            pos=SOLE_OFFSET + [0.0, 0.0, SOLE_RECESS + SOLE_THICKNESS / 2],
            friction=[0.6, 0.005, 0.0001], priority=1, condim=3,
        )

    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.visual.headlight.specular = [0.2, 0.2, 0.2]
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.93, 0.95, 0.97], rgb2=[0.62, 0.70, 0.78], width=256, height=1536,
    )
    spec.add_texture(
        name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=[0.80, 0.82, 0.84], rgb2=[0.75, 0.77, 0.80], markrgb=[0.62, 0.65, 0.68],
        width=300, height=300,
    )
    grid = spec.add_material(name="grid", texrepeat=[2, 2], texuniform=True, reflectance=0.05)
    grid.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"

    world = spec.worldbody
    world.add_light(
        pos=[2, -2, 5], dir=[-0.25, 0.3, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        castshadow=True, diffuse=[0.5, 0.5, 0.5],
    )
    world.add_geom(
        name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], material="grid"
    )
    for i, ob in enumerate(scene.obstacles):
        world.add_geom(
            name=f"obstacle_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[ob.radius, ob.height / 2, 0], pos=[ob.x, ob.y, ob.height / 2],
            rgba=[0.80, 0.30, 0.22, 1] if ob.blocks_body else [0.92, 0.60, 0.20, 1],
        )
    for i, b in enumerate(scene.blocks):
        shade = 0.62 + 0.10 * ((i * 7) % 4) / 3
        world.add_geom(
            name=f"block_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[b.half_x, b.half_y, b.height / 2], pos=[b.x, b.y, b.height / 2],
            rgba=[shade, shade * 0.95, shade * 0.86, 1],
        )
    for i, r in enumerate(scene.ramps):
        thick, angle = 0.05, r.angle
        normal = np.array([-np.sin(angle), 0.0, np.cos(angle)])
        world.add_geom(
            name=f"ramp_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[r.half_x / np.cos(angle), r.half_y, thick],
            pos=np.array([r.x, r.y, (r.low + r.high) / 2]) - thick * normal,
            quat=[np.cos(angle / 2), 0.0, -np.sin(angle / 2), 0.0], rgba=[0.70, 0.67, 0.60, 1],
        )
    for i, s in enumerate(scene.soft):
        world.add_geom(
            name=f"soft_{i}", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[s.half_x, s.half_y, s.height / 2], pos=[s.x, s.y, s.height / 2],
            rgba=[0.45, 0.62, 0.42, 1], contype=0, conaffinity=0,  # see softground.SoftBed
        )
    for i, stone in enumerate([] if controlled else scene.stones):
        ground = max([b.height for b in scene.blocks
                      if abs(stone.x - b.x) < b.half_x and abs(stone.y - b.y) < b.half_y] or [0.0])
        body = world.add_body(name=f"stone_{i}", pos=[stone.x, stone.y, ground + stone.size[2]],
                              quat=[np.cos(stone.yaw / 2), 0, 0, np.sin(stone.yaw / 2)])
        body.add_freejoint(name=f"stone_{i}")
        body.add_geom(name=f"stone_{i}", type=mujoco.mjtGeom.mjGEOM_ELLIPSOID, density=2600,
                      size=stone.size, rgba=[0.45, 0.44, 0.43, 1],
                      friction=[0.6, 0.005, 0.0005], condim=4)
    for i, item in enumerate([] if controlled else scene.items):
        body = world.add_body(name=f"item_{i}", pos=[item.x, item.y, item.z + item.height / 2])
        body.add_freejoint(name=f"item_{i}")
        body.add_geom(
            name=f"item_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, mass=item.mass,
            size=[item.radius, item.height / 2, 0], rgba=[0.16, 0.45, 0.75, 1],
            friction=[0.8, 0.01, 0.0005], condim=4,
        )
    for i, target in enumerate(scene.targets):
        world.add_geom(
            name=f"target_{i}", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.03, 0, 0],
            pos=np.asarray(target, dtype=float), rgba=[0.15, 0.65, 0.35, 0.8],
            contype=0, conaffinity=0, group=1,
        )
    return spec.compile()


def standing_posture(m: mujoco.MjModel, crouch: float = 0.35) -> np.ndarray:
    """Knees-bent reference posture (actuated joints only)."""
    values = {
        "hip_pitch": -crouch, "knee": 2 * crouch, "ankle_pitch": -crouch,
        "shoulder_pitch": 0.15, "elbow": 0.95,
    }
    q = np.zeros(m.nu)
    for i in range(m.nu):
        name = m.joint(m.actuator_trnid[i, 0]).name
        side = 1.0 if name.startswith("left") else -1.0
        for key, value in values.items():
            if key in name:
                q[i] = value
        if "shoulder_roll" in name:
            q[i] = 0.22 * side
    return q


class Robot:
    """Kinematics and dynamics evaluated on a private MjData.

    Keeping the controller's data separate from the simulator's means the
    controller only ever sees (qpos, qvel), so noise can be injected there.
    """

    def __init__(self, m: mujoco.MjModel, crouch: float = 0.35):
        self.m = m
        self.d = mujoco.MjData(m)
        self.nv, self.nu = m.nv, m.nu
        self.mass = float(np.sum(m.body_mass))
        self.foot = {s: m.body(f"{s}_ankle_roll_link").id for s in SIDES}
        self.hand = {s: m.body(f"{s}_wrist_yaw_link").id for s in SIDES}
        self.pelvis = m.body("pelvis").id
        self.torso = m.body("torso_link").id
        self.tau_max = m.actuator_forcerange[:, 1].copy()
        jnt = m.actuator_trnid[:, 0]
        assert np.array_equal(m.jnt_dofadr[jnt], np.arange(6, m.nv)), "unexpected joint order"
        self.q_min, self.q_max = m.jnt_range[jnt].T.copy()
        self.joint_names = [m.joint(j).name for j in jnt]
        # The knee can bend slightly backwards. A leg that gets there can no longer be
        # shortened by bending the right way, so the foot would drag instead of lifting.
        knees = ["knee" in n for n in self.joint_names]
        self.q_min[knees] = np.maximum(self.q_min[knees], STRAIGHTEST_KNEE)
        self.q_stand = standing_posture(m, crouch)
        self.M = np.zeros((m.nv, m.nv))
        # Contact points in the ankle frame, projected onto the sole plane.
        g = np.array([i for i in range(m.ngeom)
                      if m.geom_bodyid[i] == self.foot["left"]
                      and m.geom_type[i] == mujoco.mjtGeom.mjGEOM_SPHERE])
        self.contact_points = m.geom_pos[g].copy()
        self.contact_points[:, 2] = SOLE_OFFSET[2]

    def standing_qpos(self, x=0.0, y=0.0, yaw=0.0) -> np.ndarray:
        """Standing configuration with both soles on the ground."""
        q = np.zeros(self.m.nq)
        q[:3] = [x, y, 1.0]
        q[3], q[6] = np.cos(yaw / 2), np.sin(yaw / 2)
        q[7:] = self.q_stand
        self.update(q, np.zeros(self.nv))
        q[2] -= self.sole("left")[0][2]
        return q

    def update(self, qpos, qvel) -> None:
        m, d = self.m, self.d
        d.qpos[:], d.qvel[:] = qpos, qvel
        d.qacc[:] = 0.0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_makeM(m, d)
        mujoco.mj_fullM(m, d, self.M)
        mujoco.mj_comVel(m, d)
        mujoco.mj_passive(m, d)
        mujoco.mj_rne(m, d, 0, d.qfrc_bias)
        mujoco.mj_rnePostConstraint(m, d)  # with qacc = 0: cacc holds Jdot*qdot (minus gravity)
        self.h = d.qfrc_bias - d.qfrc_passive
        self.com = d.subtree_com[self.pelvis].copy()
        self.J_com = self.M[:3] / self.mass
        self.com_vel = self.J_com @ d.qvel
        self.com_bias = d.qfrc_bias[:3] / self.mass + m.opt.gravity

    def frame(self, body: int, offset=None):
        """Position, rotation, 6xnv Jacobian (linear, angular), velocity and Jdot*qdot."""
        m, d = self.m, self.d
        R = d.xmat[body].reshape(3, 3).copy()
        r = np.zeros(3) if offset is None else R @ offset
        p = d.xpos[body] + r
        J = np.zeros((6, self.nv))
        mujoco.mj_jac(m, d, J[:3], J[3:], p, body)
        v = J @ d.qvel
        acc = np.zeros(6)  # (angular, linear) at the body frame origin
        mujoco.mj_objectAcceleration(m, d, mujoco.mjtObj.mjOBJ_XBODY, body, acc, 0)
        w, alpha = v[3:], acc[:3]
        lin = acc[3:] + m.opt.gravity + cross(alpha, r) + cross(w, cross(w, r))
        return p, R, J, v, np.concatenate([lin, alpha])

    def sole(self, side: str):
        return self.frame(self.foot[side], SOLE_OFFSET)

    def palm(self, side: str):
        return self.frame(self.hand[side], HAND_OFFSET)

    def angular_momentum(self) -> np.ndarray:
        H = np.zeros((3, self.nv))
        mujoco.mj_angmomMat(self.m, self.d, H, self.pelvis)
        return H @ self.d.qvel


