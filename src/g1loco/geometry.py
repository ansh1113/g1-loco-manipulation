"""Small planar and SO(3) helpers shared across the stack."""

from __future__ import annotations

import numpy as np


def rot2(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s], [s, c]])


def rotz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap(angle):
    """Wrap an angle to [-pi, pi)."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def yaw_of(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


def cross(a, b) -> np.ndarray:
    """3-vector cross product; much faster than np.cross for single vectors."""
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


def on_slope(yaw: float, slope) -> np.ndarray:
    """Orientation of a foot with this heading, flat on ground that rises by ``slope`` (metres
    per metre along world x and y)."""
    c, s = np.cos(yaw), np.sin(yaw)
    x = np.array([c, s, c * slope[0] + s * slope[1]])
    z = np.array([-slope[0], -slope[1], 1.0])
    x, z = x / np.linalg.norm(x), z / np.linalg.norm(z)
    return np.column_stack([x, cross(z, x), z])


def rot_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector of R."""
    c = np.clip((R[0, 0] + R[1, 1] + R[2, 2] - 1.0) / 2.0, -1.0, 1.0)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    angle = np.arccos(c)
    if angle < 1e-6:
        return 0.5 * v
    if np.pi - angle < 1e-4:  # axis from the symmetric part near pi
        axis = np.sqrt(np.maximum(np.diag(R) + 1.0, 0.0) / 2.0)
        k = int(np.argmax(axis))
        axis = (R[:, k] + np.eye(3)[k]) / (2.0 * axis[k])
        return angle * axis / np.linalg.norm(axis)
    return angle / (2.0 * np.sin(angle)) * v


def rot_exp(v: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (Rodrigues)."""
    angle = float(np.linalg.norm(v))
    if angle < 1e-9:
        return np.eye(3)
    x, y, z = np.asarray(v) / angle
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def convex_hull(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise hull (monotone chain) of (n, 2) points."""
    pts = sorted(map(tuple, np.asarray(points, dtype=float)))

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2:
                (ax, ay), (bx, by) = out[-2], out[-1]
                if (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax) > 1e-12:
                    break
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(reversed(pts)))


def halfplanes(hull: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(A, b) such that A p <= b describes the CCW polygon; rows are unit normals."""
    edge = np.roll(hull, -1, axis=0) - hull
    A = np.column_stack([edge[:, 1], -edge[:, 0]])
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    return A, np.einsum("ij,ij->i", A, hull)


def polygon_margin(point: np.ndarray, hull: np.ndarray) -> float:
    """Signed distance to the nearest edge line; positive means inside."""
    A, b = halfplanes(hull)
    return float(np.min(b - A @ point))


def rect(center, yaw: float, half_x: float, half_y: float) -> np.ndarray:
    corners = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [half_x, half_y]
    return corners @ rot2(yaw).T + np.asarray(center)
