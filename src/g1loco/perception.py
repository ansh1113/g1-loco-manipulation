"""What the robot sees: a head-mounted depth camera feeding an elevation map.

The camera sits where the G1 carries its RealSense D435 and looks down at the ground ahead.
Its depth image is turned into points with the robot's *own estimate* of where the camera is,
so calibration, attitude and odometry errors end up in the map as they would in reality.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy import ndimage

from .geometry import rot2
from .model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH

CAMERA_POS = np.array([0.0576, 0.0175, 0.4299])  # in the torso frame
CAMERA_PITCH = 0.8308  # rad below horizontal


@dataclass
class CameraConfig:
    fov: tuple = (87.0, 58.0)  # degrees, horizontal and vertical
    rays: tuple = (88, 56)
    max_range: float = 3.0
    depth_noise: float = 0.002  # m, plus a part that grows with the square of the distance
    depth_noise_sq: float = 0.002
    dropout: float = 0.02  # share of pixels without a reading
    period: float = 0.1  # s between images


class DepthCamera:
    def __init__(self, config: CameraConfig | None = None, seed: int = 0):
        self.cfg = c = config or CameraConfig()
        self.rng = np.random.default_rng(seed)
        half = np.tan(np.deg2rad(c.fov) / 2)
        u, v = np.meshgrid(np.linspace(-1, 1, c.rays[0]) * half[0],
                           np.linspace(-1, 1, c.rays[1]) * half[1])
        rays = np.column_stack([np.ones(u.size), -u.ravel(), -v.ravel()])
        self.depth_scale = 1.0 / np.linalg.norm(rays, axis=1)
        s, k = np.sin(CAMERA_PITCH), np.cos(CAMERA_PITCH)
        tilt = np.array([[k, 0, s], [0, 1, 0], [-s, 0, k]])
        self.rays = (rays * self.depth_scale[:, None]) @ tilt.T  # unit vectors, torso frame

    def shoot(self, m, d, torso: int) -> np.ndarray:
        """Range along every ray (nan without a reading), from the true simulator state."""
        c = self.cfg
        R = d.xmat[torso].reshape(3, 3)
        origin = d.xpos[torso] + R @ CAMERA_POS
        n = len(self.rays)
        geom, dist = np.zeros(n, np.int32), np.zeros(n)
        group = np.array([1, 0, 0, 1, 0, 0], np.uint8)  # scene and robot collision shapes
        mujoco.mj_multiRay(m, d, origin, (self.rays @ R.T).ravel(), group, 1, -1, geom, dist,
                           None, n, c.max_range)
        hit = geom >= 0
        # Drop what the robot sees of itself and of what it carries. Loose stones stay.
        stays = [b == 0 or m.body(b).name.startswith("stone_") for b in range(m.nbody)]
        hit[hit] = np.array(stays)[m.geom_bodyid[geom[hit]]]
        depth = dist * self.depth_scale
        noise = c.depth_noise + c.depth_noise_sq * depth**2
        dist = dist + self.rng.normal(0, 1, n) * noise / self.depth_scale
        hit &= self.rng.random(n) > c.dropout
        return np.where(hit, dist, np.nan)

    def points(self, ranges, position, rotation) -> tuple[np.ndarray, np.ndarray]:
        """Hit points in the frame in which the torso pose is given, and their noise (m)."""
        ok = np.isfinite(ranges)
        local = CAMERA_POS + self.rays[ok] * ranges[ok, None]
        depth = ranges[ok] * self.depth_scale[ok]
        noise = self.cfg.depth_noise + self.cfg.depth_noise_sq * depth**2
        return position + local @ np.asarray(rotation).T, noise


@dataclass
class MapConfig:
    cell: float = 0.025
    size: tuple = (12.0, 8.0)  # m, centred a little ahead of the start
    origin: tuple = (-3.0, -4.0)
    seen: float = 0.4  # share of the sole that must be seen before it can be ruled out
    flatness: float = 0.008  # height range allowed under one foot (m), or half of it hangs
    evenness: float = 0.006  # the same around a sloping plane: stricter, as a fit hides a part
    ridge: float = 0.0025  # how far the middle of the sole may stand proud of its ends
    max_slope: float = 0.27  # steepest ground to step on (m per m)
    foot_margin: float = 0.015
    spare_margin: float = 0.030  # wanted in addition, for a map that is a little off
    tall: float = 0.30  # sticks out this much above its surroundings: hits the body
    cell_noise: float = 0.0015  # m, error shared by all points of one image in a cell
    forgetting: float = 0.0008  # m per image, how fast an old height loses its weight
    doubt: float = 3.0  # extra height range allowed per standard deviation of the map


class HeightMap:
    """Robot-centric elevation map with the queries that footstep planning needs."""

    def __init__(self, config: MapConfig | None = None):
        self.cfg = c = config or MapConfig()
        shape = tuple(int(round(s / c.cell)) for s in c.size)
        self.height = np.zeros(shape)
        self.count = np.zeros(shape)
        self.var = np.full(shape, 0.01**2)
        self.version = 0
        self._derived = None
        self._soles: dict = {}
        self._tops: dict = {}  # highest point within a radius of every cell
        m = c.foot_margin
        gx = np.linspace(-FOOT_HALF_LENGTH - m, FOOT_HALF_LENGTH + m, 10)
        gy = np.linspace(-FOOT_HALF_WIDTH - 0.005 - m, FOOT_HALF_WIDTH + 0.005 + m, 5)
        self._sole = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1).reshape(-1, 2)
        self._bare_sole = self._sole * np.array([
            FOOT_HALF_LENGTH / (FOOT_HALF_LENGTH + m), (FOOT_HALF_WIDTH + 0.005) / gy.max()])
        grow = 1 + c.spare_margin / np.abs(self._sole).max(0)
        self._wide_sole = np.vstack([self._sole, self._sole * grow])

    @classmethod
    def from_scene(cls, scene, config: MapConfig | None = None) -> HeightMap:
        """The exact map, for tests and for planning with a known world."""
        hm = cls(config)
        c = hm.cfg
        i, j = np.indices(hm.height.shape)
        x = c.origin[0] + (i + 0.5) * c.cell
        y = c.origin[1] + (j + 0.5) * c.cell
        for b in scene.blocks:
            inside = (abs(x - b.x) <= b.half_x) & (abs(y - b.y) <= b.half_y)
            hm.height[inside] = np.maximum(hm.height[inside], b.height)
        for s in scene.soft:
            inside = (abs(x - s.x) <= s.half_x) & (abs(y - s.y) <= s.half_y)
            hm.height[inside] = np.maximum(hm.height[inside], s.height)
        for r in scene.ramps:
            inside = (abs(x - r.x) <= r.half_x) & (abs(y - r.y) <= r.half_y)
            hm.height[inside] = np.maximum(hm.height[inside], r.height_at(x)[inside])
        for o in scene.obstacles:
            inside = np.hypot(x - o.x, y - o.y) <= o.radius + c.cell / 2
            hm.height[inside] = np.maximum(hm.height[inside], o.height)
        hm.count[:] = 100.0
        hm.var[:] = 0.0
        hm.version = 1
        return hm

    # ---------------------------------------------------------------- building
    def index(self, xy) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        ij = np.floor((np.asarray(xy) - c.origin) / c.cell).astype(int)
        i = np.clip(ij[..., 0], 0, self.height.shape[0] - 1)
        j = np.clip(ij[..., 1], 0, self.height.shape[1] - 1)
        return i, j

    def insert(self, points: np.ndarray, noise: np.ndarray) -> None:
        """Fuse one image worth of points."""
        shape = self.height.shape
        inside = ((points[:, :2] > self.cfg.origin)
                  & (points[:, :2] < np.add(self.cfg.origin, self.cfg.size))).all(1)
        points, noise = points[inside], noise[inside]
        if not len(points):
            return
        flat = np.ravel_multi_index(self.index(points[:, :2]), shape)
        n = np.bincount(flat, minlength=self.height.size)
        seen = np.flatnonzero(n)
        mean = np.bincount(flat, points[:, 2], minlength=self.height.size)[seen] / n[seen]
        top = np.full(self.height.size, -np.inf)
        np.maximum.at(top, flat, points[:, 2])
        top = top[seen]
        new = np.where(top - mean > 0.04, top, mean)  # on the side of something: take its top
        spread = np.bincount(flat, noise**2, minlength=self.height.size)[seen] / n[seen] ** 2
        spread += self.cfg.cell_noise**2
        h, k, var = (a.reshape(-1) for a in (self.height, self.count, self.var))
        old = h[seen]
        # A tall object seen lower down in this image is still as tall as before.
        new = np.where((k[seen] > 0) & (old > self.cfg.tall) & (new > 0.1) & (new < old), old, new)
        before = np.where(k[seen] > 0, var[seen] + self.cfg.forgetting**2, 1e6)
        # A clear jump is a change in the scene or an edge, not noise: start over.
        before[abs(new - old) > 0.03 + 4 * np.sqrt(spread)] = 1e6
        gain = before / (before + spread)
        h[seen] = old + gain * (new - old)
        var[seen] = gain * spread
        k[seen] += n[seen]
        self.version += 1

    def _layers(self):
        """Heights with unseen cells filled in, and distance to the nearest tall object."""
        if self._derived is None or self._derived[0] != self.version:
            known = self.count > 0
            if known.any() and not known.all():
                i, j = ndimage.distance_transform_edt(~known, return_distances=False,
                                                      return_indices=True)
                filled = self.height[i, j]
            else:
                filled = self.height
            tall = filled - ndimage.minimum_filter(filled, 17) > self.cfg.tall
            far = np.full(filled.shape, 10.0)
            if tall.any():
                far = ndimage.distance_transform_edt(~tall) * self.cfg.cell
            self._derived = (self.version, filled, far)
            self._soles, self._tops = {}, {}
        return self._derived[1:]

    # ----------------------------------------------------------------- queries
    def foothold(self, x: float, y: float, yaw: float, slack: float = 0.0) -> tuple[bool, float]:
        """Is there room for a whole foot here, and at which height?"""
        return self.surface(x, y, yaw, slack)[:2]

    def surface(self, x: float, y: float, yaw: float, slack: float = 0.0):
        """The same, plus how the ground rises there along world x and y."""
        filled, _ = self._layers()
        cells = self.index(self._sole @ rot2(yaw).T + (x, y))
        h = filled[cells]
        known = self.count[cells] > 0
        z = float(np.median(h))
        if known.mean() < self.cfg.seen:
            return True, z, (0.0, 0.0)
        doubt = slack + self.cfg.doubt * math.sqrt(self.var[cells][known].mean())
        if h[known].max() - h[known].min() < self.cfg.flatness + doubt:
            return True, z, (0.0, 0.0)
        at = np.stack(cells, -1) * self.cfg.cell + self.cfg.origin + self.cfg.cell / 2 - (x, y)
        ok, centre, slope, _ = self._incline(h[None], known[None], at[None], doubt, yaw)
        return (True, float(centre[0]), tuple(slope[0])) if ok[0] else (False, z, (0.0, 0.0))

    def _incline(self, h, known, at, doubt, yaw):
        """Fit a plane to every row of heights ``h``, measured at ``at`` relative to the sole
        centre. Returns whether a foot can stand on it, height, slope and unevenness.

        A ridge under the middle of the sole is a small unevenness, but the foot rocks on it.
        Averages over the middle and the ends show it despite the noise of the map."""
        w = known.astype(float)
        n = np.maximum(w.sum(1), 1.0)[:, None]
        p0, h0 = (w[..., None] * at).sum(1) / n, (w * h).sum(1)[:, None] / n
        p, dh = at - p0[:, None], h - h0
        xx, xy, yy = ((w * p[..., i] * p[..., j]).sum(1) for i, j in ((0, 0), (0, 1), (1, 1)))
        xh, yh = ((w * p[..., i] * dh).sum(1) for i in (0, 1))
        det = np.maximum(xx * yy - xy**2, 1e-12)
        slope = np.stack([yy * xh - xy * yh, xx * yh - xy * xh], -1) / det[:, None]
        off = dh - (p * slope[:, None]).sum(-1)
        uneven = np.where(known, off, -np.inf).max(1) - np.where(known, off, np.inf).min(1)
        middle = abs(at @ [math.cos(yaw), math.sin(yaw)]) < FOOT_HALF_LENGTH / 3
        parts = [(off * w * part).sum(1) / np.maximum((w * part).sum(1), 1.0)
                 for part in (middle, ~middle)]
        ok = (uneven < self.cfg.evenness + doubt) & (parts[0] - parts[1] < self.cfg.ridge) & (
            np.linalg.norm(slope, axis=1) < self.cfg.max_slope)
        return ok, h0[:, 0] - (p0 * slope).sum(1), slope, uneven

    def sole_maps(self, yaw: float) -> tuple[np.ndarray, ...]:
        """For a foot centred on every cell: usable?, mean height, highest point, seen?,
        roughness, roughness including a spare margin around the sole, and gradient.

        Same test as ``foothold`` with the heading rounded to 7.5 degrees, but for the whole
        map at once, which is what makes A* over thousands of footholds quick.
        """
        filled, _ = self._layers()
        k = int(round(yaw / (np.pi / 24))) % 24  # a rectangle repeats every half turn
        if k not in self._soles:
            pad = 10
            R = rot2(k * np.pi / 24)
            offsets, wide = (np.unique(np.round(p @ R.T / self.cfg.cell).astype(int), axis=0) + pad
                             for p in (self._sole, self._wide_sole))
            h = np.pad(filled, pad, mode="edge")
            known = np.pad(self.count > 0, pad, mode="edge")
            var = np.pad(self.var, pad, mode="edge") * known
            nx, ny = filled.shape
            low, high = np.full((nx, ny), np.inf), np.full((nx, ny), -np.inf)
            mean, doubt, share = (np.zeros((nx, ny)) for _ in range(3))
            for i, j in offsets:
                window = np.s_[i : i + nx, j : j + ny]
                part, ok = h[window], known[window]
                np.minimum(low, part, out=low, where=ok)
                np.maximum(high, part, out=high, where=ok)
                mean += part
                doubt += var[window]
                share += ok
            n = len(offsets)
            allowed = self.cfg.flatness + self.cfg.doubt * np.sqrt(doubt / np.maximum(share, 1))
            seen = share >= self.cfg.seen * n
            wide_low, wide_high = np.where(seen, low, 0.0), np.where(seen, high, 0.0)
            for i, j in wide:
                window = np.s_[i : i + nx, j : j + ny]
                np.minimum(wide_low, h[window], out=wide_low, where=known[window] & seen)
                np.maximum(wide_high, h[window], out=wide_high, where=known[window] & seen)
            free, centre = ~seen | (high - low < allowed), mean / n
            top, rough = np.maximum(high, centre), np.where(seen, high - low, 0.0)
            wide_rough, gradient = wide_high - wide_low, np.zeros((nx, ny))
            # What is not level may still be a ramp.
            i, j = np.nonzero(~free & (high - low < 0.10))
            if len(i):
                doubt = (allowed - self.cfg.flatness)[i, j]
                fits = []
                for cells in (offsets, wide):
                    a, b = i[:, None] + cells[:, 0], j[:, None] + cells[:, 1]
                    at = np.broadcast_to((cells - pad) * self.cfg.cell, (len(i), len(cells), 2))
                    fits.append(self._incline(h[a, b], known[a, b], at, doubt,
                                              k * np.pi / 24))
                ok, z, slope, uneven = fits[0]
                i, j = i[ok], j[ok]
                free[i, j], centre[i, j], rough[i, j] = True, z[ok], uneven[ok]
                gradient[i, j] = np.linalg.norm(slope[ok], axis=-1)
                top[i, j], wide_rough[i, j] = z[ok] + uneven[ok] / 2, fits[1][3][ok]
            self._soles[k] = free, centre, top, seen, rough, wide_rough, gradient
        return self._soles[k]

    def cell(self, x: float, y: float) -> tuple[int, int]:
        c, (nx, ny) = self.cfg, self.height.shape
        return (min(max(int((x - c.origin[0]) / c.cell), 0), nx - 1),
                min(max(int((y - c.origin[1]) / c.cell), 0), ny - 1))

    def clearance(self, x: float, y: float) -> float:
        """Distance from the body axis to the nearest tall object."""
        return float(self._layers()[1][self.index((x, y))])

    def top(self, x: float, y: float, radius: float) -> float:
        """Highest ground or object within ``radius`` of a point."""
        filled, _ = self._layers()
        n = int(radius / self.cfg.cell + 1e-9)
        if n not in self._tops:  # for the whole map at once: planning asks thousands of times
            i, j = np.mgrid[-n : n + 1, -n : n + 1]
            self._tops[n] = ndimage.maximum_filter(
                filled, footprint=np.hypot(i, j) * self.cfg.cell <= radius + 1e-9)
        return float(self._tops[n][self.index((x, y))])

    def highest(self, start, end, yaw: float, margin: bool = True, slope=(0.0, 0.0)) -> float:
        """How high the centre of a sole tilted by ``slope`` must be on a straight path between
        two foot positions to clear the ground. Without ``margin``, only just."""
        filled, _ = self._layers()
        sole = (self._sole if margin else self._bare_sole) @ rot2(yaw).T
        s = np.linspace(0.0, 1.0, 9)[:, None, None]
        path = np.asarray(start) + s * (np.asarray(end) - start)
        return float((filled[self.index(path + sole)] - sole @ slope).max())

    def way_clear(self, start, end, yaw: float, z: float, slope=(0.0, 0.0)) -> float:
        """Share of a straight path that a sole at height ``z`` can move along freely."""
        filled, _ = self._layers()
        s = np.linspace(0.0, 1.0, 17)
        path = np.asarray(start) + s[:, None, None] * (np.asarray(end) - start)
        sole = self._sole @ rot2(yaw).T
        blocked = (filled[self.index(path + sole)] - sole @ slope).max(1) > z
        return float(s[max(int(np.argmax(blocked)) - 1, 0)]) if blocked.any() else 1.0

    def safe_regions(self, x, y, yaw, height, rise: float, limit: float = 0.36,
                     step: float = 0.02, most: int = 60):
        """Boxes ((x_min, x_max), (y_min, y_max)) in the foot frame around a point, inside
        which a foot can land anywhere on the same surface, at most ``rise`` above or below
        ``height``.

        Together they cover all the free ground nearby, each box as large as it can be. On
        narrow treads that takes many boxes, and a missing one could be the spot aimed for.
        """
        filled, _ = self._layers()
        reach = np.arange(-limit, limit + 1e-9, step)
        gx, gy = np.meshgrid(reach, reach, indexing="ij")
        centres = np.stack([gx, gy], -1)[:, :, None] + self._sole
        cells = self.index(centres @ rot2(yaw).T + (x, y))
        h = filled[cells]
        doubt = self.cfg.doubt * np.sqrt(self.var[cells].mean(2))
        known = self.count[cells] > 0
        spread = np.where(known, h, -np.inf).max(2) - np.where(known, h, np.inf).min(2)
        free = (known.mean(2) < self.cfg.seen) | (spread < self.cfg.flatness + doubt)
        z, slopes = np.median(h, 2), np.zeros((*free.shape, 2))
        ramp = ~free & (spread < 0.10)
        if ramp.any():
            c = self.cfg
            at = np.stack(cells, -1) * c.cell + c.origin + c.cell / 2 - (x, y)
            at = (at - (np.stack([gx, gy], -1) @ rot2(yaw).T)[:, :, None])[ramp]
            ok, centre, slope, _ = self._incline(h[ramp], known[ramp], at, doubt[ramp], yaw)
            z[ramp] = np.where(ok, centre, z[ramp])
            slopes[ramp] = np.where(ok[:, None], slope @ rot2(yaw), 0.0)  # in the foot frame
            free[ramp] = ok
        free &= abs(z - height) <= rise
        room = ndimage.distance_transform_cdt(np.pad(free, 1))[1:-1, 1:-1]
        out: list = []
        while len(out) < most and room.any():
            i, j = np.unravel_index(np.argmax(room), room.shape)
            plane = z[i, j] + slopes[i, j, 0] * (gx - gx[i, j]) + slopes[i, j, 1] * (gy - gy[i, j])
            (a, b), (c, d) = self._grow(free & (abs(z - plane) < 0.02), int(i), int(j))
            room[a : b + 1, c : d + 1] = 0
            out.append(((float(reach[a]), float(reach[b])), (float(reach[c]), float(reach[d]))))
        return out

    @staticmethod
    def _grow(free, i, j):
        """Grow a box of free cells around cell (i, j); returns its index ranges."""
        lo, hi = [i, j], [i, j]
        growing = [(0, -1), (0, 1), (1, -1), (1, 1)]
        while growing:
            for axis, sign in list(growing):
                a, b = list(lo), list(hi)
                edge = b if sign > 0 else a
                edge[axis] += sign
                if (0 <= edge[axis] < free.shape[axis]
                        and free[a[0] : b[0] + 1, a[1] : b[1] + 1].all()):
                    lo, hi = a, b
                else:
                    growing.remove((axis, sign))
        return (lo[0], hi[0]), (lo[1], hi[1])
