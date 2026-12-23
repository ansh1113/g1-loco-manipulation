"""Offscreen video of a recorded run, with the controller's plan drawn into the scene.

Frames are rendered in parallel processes; set ``MUJOCO_GL=egl`` on a headless machine.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .geometry import on_slope
from .model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH, Scene, build_model

LEFT, RIGHT = (0.16, 0.47, 0.84, 0.55), (0.92, 0.41, 0.20, 0.55)
COM, ZMP, PUSH = (0.10, 0.10, 0.12, 1), (0.85, 0.10, 0.45, 1), (0.85, 0.15, 0.15, 1)


@dataclass
class Camera:
    azimuth: float = 130.0
    elevation: float = -18.0
    distance: float = 3.0
    height: float = 0.65
    fixed: tuple | None = None  # look at a fixed (x, y) instead of following the robot


def _add(scene, kind, size, pos, mat, rgba):
    if scene.ngeom >= scene.maxgeom:
        return None
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(geom, kind, np.asarray(size, float), np.asarray(pos, float),
                        np.asarray(mat, float).ravel(), np.asarray(rgba, np.float32))
    scene.ngeom += 1
    return geom


def _overlay(scene, frame):
    eye = np.eye(3)
    for side, x, y, yaw, z, slope in frame.get("footholds", ()):
        _add(scene, mujoco.mjtGeom.mjGEOM_BOX, [FOOT_HALF_LENGTH, FOOT_HALF_WIDTH + 0.008, 0.002],
             [x, y, z + 0.003], on_slope(yaw, slope), LEFT if side == "left" else RIGHT)
    com = frame["com"]
    disc = mujoco.mjtGeom.mjGEOM_CYLINDER
    _add(scene, disc, [0.016, 0.002, 0], [com[0], com[1], 0.007], eye, COM)
    if "zmp_cmd" in frame:
        _add(scene, disc, [0.013, 0.002, 0], [*frame["zmp_cmd"], 0.010], eye, ZMP)
    f = np.append(frame["push"], 0.0)
    size = np.linalg.norm(f)
    if size > 1.0:
        tip = np.array([com[0], com[1], com[2] + 0.35])
        tail = tip - f / size * (0.25 + size / 400)
        g = _add(scene, mujoco.mjtGeom.mjGEOM_ARROW, [0.02, 0.02, 0.4], tail, eye, PUSH)
        if g is not None:
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.03, tail, tip)


def _worker(args):
    scene, frames, camera, size, path = args
    import imageio.v2 as imageio

    m = build_model(scene)
    m.vis.quality.shadowsize, m.vis.map.shadowclip = 4096, 3.0  # no speckled floor
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = camera.azimuth, camera.elevation, camera.distance
    with mujoco.Renderer(m, size[1], size[0]) as r:
        for i, frame in frames:
            d.qpos[:] = frame["qpos"]
            mujoco.mj_forward(m, d)
            cam.lookat[:] = [*(camera.fixed or frame["look"]), camera.height]
            r.update_scene(d, cam)
            _overlay(r.scene, frame)
            imageio.imwrite(f"{path}/{i:05d}.png", r.render(), compress_level=1)


def frames_from_log(log: dict, fps: int = 30, speed: float = 1.0, start: float = 0.0,
                    end: float = np.inf) -> list[dict]:
    t = np.asarray(log["t"])
    times = np.arange(max(start, t[0]), min(end, t[-1]), speed / fps)
    keys = [k for k in ("qpos", "com", "zmp_cmd", "footholds", "push") if k in log]
    com = np.asarray(log["com"])[:, :2]
    kernel = np.ones(401) / 401  # smooth camera motion
    look = np.column_stack([np.convolve(np.pad(c, 200, mode="edge"), kernel, "valid")
                            for c in com.T])
    idx = np.searchsorted(t, times).clip(max=len(t) - 1)
    return [{**{k: log[k][i] for k in keys}, "look": tuple(look[i])} for i in idx]


def render_images(scene: Scene, frames: list[dict], folder, camera: Camera | None = None,
                  size=(960, 540), workers: int | None = None) -> None:
    """Render frames to ``folder/00000.png`` and so on."""
    os.environ.setdefault("MUJOCO_GL", "egl" if os.name == "posix" else "glfw")
    workers = workers or min(os.cpu_count() or 1, 8)
    numbered = list(enumerate(frames))
    jobs = [(scene, numbered[k::workers], camera or Camera(), size, str(folder))
            for k in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        pool.map(_worker, jobs)


def encode(folder, output, fps: int = 30) -> Path:
    """Join numbered images to an .mp4 or .gif."""
    import subprocess

    import imageio_ffmpeg

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
              "-framerate", str(fps), "-i", f"{folder}/%05d.png"]
    if output.suffix == ".gif":
        ffmpeg += ["-vf", "split[a][b];[a]palettegen=max_colors=128[p];"
                   "[b][p]paletteuse=dither=bayer:bayer_scale=4"]
    else:
        ffmpeg += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23"]
    subprocess.run([*ffmpeg, str(output)], check=True)
    return output


def render_video(scene: Scene, frames: list[dict], output, camera: Camera | None = None,
                 size=(960, 540), fps: int = 30, workers: int | None = None) -> Path:
    """Render frames to an .mp4 or .gif."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        render_images(scene, frames, tmp, camera, size, workers)
        return encode(tmp, output, fps)
