"""Soft ground: a bed of springs under the soles.

MuJoCo can soften a contact, but it then softens the friction as well, and a foot that stands on
such a mat creeps sideways as if it were oiled. Here every small area of the sole presses its own
spring into the ground, with damping, no pull, and dry friction that sticks until it slips. The
foot sinks, tilts and stands firm the way it does on turf or on a gym mat.
"""

from __future__ import annotations

import mujoco
import numpy as np

from .model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH, SIDES, SOLE_OFFSET

CELLS = 8, 4  # along and across the sole


class SoftBed:
    substeps = 4  # physics steps per control tick, as the springs are stiff

    def __init__(self, m: mujoco.MjModel, patches, feet: dict[str, int], relax: float = 0.01):
        self.m, self.patches, self.feet, self.relax = m, patches, feet, relax
        grid = [(np.arange(n) + 0.5) / n * 2 - 1 for n in CELLS]
        half_width = FOOT_HALF_WIDTH + 0.005  # the same sole that the map and the planner use
        xy = np.stack(np.meshgrid(*grid, indexing="ij"), -1).reshape(-1, 2)
        self.cells = np.c_[xy * [FOOT_HALF_LENGTH, half_width], np.zeros(len(xy))] + SOLE_OFFSET
        self.friction = {s: max(m.geom_friction[g, 0] for g in range(m.ngeom)
                                if m.geom_bodyid[g] == b and m.geom_contype[g])
                         for s, b in feet.items()}
        self.anchor = {s: np.full((len(xy), 2), np.nan) for s in SIDES}  # where each cell sticks
        self.load = dict.fromkeys(SIDES, 0.0)  # vertical force on each foot (N)

    def surface(self, x, y):
        """Height and stiffness of the soft ground at some points (-inf where there is none)."""
        height, stiffness = np.full(np.shape(x), -np.inf), np.zeros(np.shape(x))
        for p in self.patches:
            inside = (abs(x - p.x) <= p.half_x) & (abs(y - p.y) <= p.half_y)
            height, stiffness = (np.where(inside, a, b) for a, b in (
                (p.height, height), (p.stiffness, stiffness)))
        return height, stiffness

    def apply(self, d: mujoco.MjData) -> None:
        """Set the ground's forces on both feet for the next physics step."""
        vel = np.zeros(6)
        for s, b in self.feet.items():
            arm = self.cells @ d.xmat[b].reshape(3, 3).T
            p = d.xpos[b] + arm
            height, k = self.surface(p[:, 0], p[:, 1])
            k = k / len(p)
            depth, anchor = height - p[:, 2], self.anchor[s]
            touching = depth > 0.0
            anchor[~touching] = np.nan
            self.load[s] = 0.0
            d.xfrc_applied[b] = 0.0
            if not touching.any():
                continue
            mujoco.mj_objectVelocity(self.m, d, mujoco.mjtObj.mjOBJ_XBODY, b, vel, 0)
            v = vel[3:] + np.cross(vel[:3], arm)
            new = touching & np.isnan(anchor[:, 0])
            anchor[new] = p[new, :2]
            push = np.where(touching, np.maximum(k * (np.where(touching, depth, 0.0)
                                                      - self.relax * v[:, 2]), 0.0), 0.0)
            stuck = np.where(touching[:, None], anchor, p[:, :2])
            pull = k[:, None] * (stuck - p[:, :2] - self.relax * v[:, :2])
            size, most = np.linalg.norm(pull, axis=1), self.friction[s] * push
            slips = touching & (size > most)
            pull[slips] *= (most[slips] / size[slips])[:, None]
            # A slipping cell drags its anchor along.
            held = pull / np.maximum(k, 1e-9)[:, None] + self.relax * v[:, :2]
            anchor[slips] = (p[:, :2] + held)[slips]
            pull[~touching] = 0.0
            force = np.c_[pull, push]
            total = force.sum(0)
            about = d.xipos[b] - d.xpos[b]  # MuJoCo applies the force at the centre of mass
            d.xfrc_applied[b] = np.r_[total, np.cross(arm - about, force).sum(0)]
            self.load[s] = float(total[2])
