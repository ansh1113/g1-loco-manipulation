"""Video of a run together with what the robot saw, believed and felt at every moment.

Needs a ``Simulation`` with ``record=True`` and ``vision=True``. Everything outside the
third-person view is the robot's own data: its depth image, the height map it built from
those images, its estimated pose and the foot forces it infers from its joint torques.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import tempfile
from pathlib import Path

import numpy as np

from .geometry import rect, rot2
from .model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH
from .render import Camera, encode, frames_from_log, render_images

LEFT, RIGHT, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
UNSEEN = "#d5d5d5"
SIZE, DPI = (12.8, 7.2), 100


def _collect(sim, times) -> list[dict]:
    """The robot's data at each video frame."""
    log, t = sim.log, np.asarray(sim.log["t"])
    seen_at = np.array([v["t"] for v in sim.views])
    forces = np.asarray(log["forces"], dtype=float)
    weight = sim.robot.mass * 9.81
    out = []
    for now in times:
        k = min(int(np.searchsorted(t, now)), len(t) - 1)
        past = np.arange(max(0, k - int(4.0 / sim.scene.timestep)), k + 1, 10)
        events = [e for e in sim.events if e[0] <= now + 1e-6]
        text = events[-1][1] if events else "Standing"
        if "new footstep plan" in text and now - events[-1][0] > 1.2:  # only a short notice
            text = next((e[1] for e in reversed(events) if "new footstep" not in e[1]), text)
        out.append({
            "t": now, "text": text, "view": sim.views[max(0, np.searchsorted(seen_at, now) - 1)],
            "feet": log["feet"][k], "stance": log["stance"][k], "footholds": log["footholds"][k],
            "com": log["com"][k][:2], "zmp": np.asarray(log["zmp_cmd"][k]),
            "past": t[past] - now, "forces": forces[past] / weight * 100,
        })
    return out


def _panel(fig, box, title):
    ax = fig.add_axes(box)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
    ax.tick_params(length=0, labelsize=8.5, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def _draw(fig, frame, image, rays, cell, origin):
    import matplotlib.pyplot as plt

    fig.clf()
    ax = fig.add_axes([0, 0.335, 0.625, 0.665])
    ax.imshow(image, aspect="auto")
    ax.axis("off")
    ax.text(0.02, 0.955, frame["text"], transform=ax.transAxes, fontsize=14, color=INK,
            va="top", weight="bold")
    ax.text(0.98, 0.955, f"{frame['t']:.1f} s", transform=ax.transAxes, fontsize=12, color=INK,
            va="top", ha="right")

    view = frame["view"]
    ax = _panel(fig, [0.65, 0.625, 0.28, 0.32], "What the robot sees: depth camera")
    cmap = plt.get_cmap("Blues_r").copy()
    cmap.set_bad(UNSEEN)
    im = ax.imshow(view["depth"].reshape(rays[1], rays[0]), cmap=cmap, vmin=0.4, vmax=3.0,
                   aspect="auto", interpolation="nearest")
    ax.set(xticks=[], yticks=[])
    bar = fig.colorbar(im, cax=fig.add_axes([0.94, 0.625, 0.01, 0.32]), ticks=[0.5, 1, 2, 3])
    bar.ax.set_yticklabels(["0.5 m", "1 m", "2 m", "3 m"])

    ax = _panel(fig, [0.65, 0.075, 0.28, 0.475], "What it knows: height map and planned steps")
    cmap = plt.get_cmap("YlOrBr").copy()
    cmap.set_bad(UNSEEN)
    h, (i, j) = view["height"], view["corner"]
    x0, y0 = origin[0] + i * cell, origin[1] + j * cell
    # Seen from above with forward (x) up and the robot's left (y) to the left.
    im = ax.imshow(h, cmap=cmap, vmin=-0.02, vmax=0.25, origin="lower", interpolation="nearest",
                   extent=[y0, y0 + h.shape[1] * cell, x0, x0 + h.shape[0] * cell])
    for side, x, y, yaw, *_ in frame["footholds"]:
        outline = rect((x, y), yaw, FOOT_HALF_LENGTH, FOOT_HALF_WIDTH)[:, ::-1]
        ax.add_patch(plt.Polygon(outline, facecolor="none", lw=1.6,
                                 edgecolor=LEFT if side == "left" else RIGHT))
    for (x, y, _, yaw), color in zip(frame["feet"], (LEFT, RIGHT), strict=True):
        ax.add_patch(plt.Polygon(rect((x, y), yaw, FOOT_HALF_LENGTH, FOOT_HALF_WIDTH)[:, ::-1],
                                 facecolor=color, lw=0))
    ax.set(xlim=(y0 + h.shape[1] * cell, y0), ylim=(x0, x0 + h.shape[0] * cell), xticks=[],
           yticks=[])
    bar = fig.colorbar(im, cax=fig.add_axes([0.94, 0.075, 0.01, 0.475]), ticks=[0, 0.1, 0.2, 0.25])
    bar.ax.set_yticklabels(["0 cm", "10", "20", "25+"])
    for b in (fig.axes[2], fig.axes[4]):
        b.tick_params(length=0, labelsize=8.5, colors=MUTED)
        for spine in b.spines.values():
            spine.set_visible(False)
    fig.text(0.65, 0.035, "Filled: its feet now. Outlined: where it will step. Grey: not seen yet.",
             fontsize=8.5, color=MUTED)

    ax = _panel(fig, [0.045, 0.075, 0.33, 0.2], "Load on each foot, estimated (% of body weight)")
    for k, (name, color) in enumerate((("left", LEFT), ("right", RIGHT))):
        ax.plot(frame["past"], frame["forces"][:, k], color=color, lw=1.8, label=name)
    ax.set(xlim=(-4, 0), ylim=(0, 200), yticks=[0, 100, 200], xticks=[-4, -3, -2, -1, 0],
           xticklabels=["-4 s", "-3 s", "-2 s", "-1 s", "now"])
    ax.grid(color=GRID, lw=0.8)
    ax.legend(loc="upper left", ncols=2, fontsize=8.5, frameon=False, borderaxespad=0.1)

    ax = _panel(fig, [0.405, 0.075, 0.2, 0.2], "Balance, from above")
    feet = np.array([f[:2] for f in frame["feet"]])
    middle, yaw = feet.mean(0), float(np.mean([f[3] for f in frame["feet"]]))
    turn = rot2(yaw).T

    def place(points):
        return (np.atleast_2d(points) - middle) @ turn.T * [1, 1]

    for (x, y, _, foot_yaw), down, color in zip(frame["feet"], frame["stance"], (LEFT, RIGHT),
                                                strict=True):
        outline = place(rect((x, y), foot_yaw, FOOT_HALF_LENGTH, FOOT_HALF_WIDTH))[:, ::-1]
        ax.add_patch(plt.Polygon(outline, facecolor=color if down else "none", edgecolor=color,
                                 alpha=0.45 if down else 1.0, lw=1.4))
    for point, marker, label in ((frame["com"], "o", "centre of mass"),
                                 (frame["zmp"], "x", "balance point")):
        x, y = place(point)[0]
        ax.plot(y, x, marker, color=INK, ms=6, mew=2, ls="none", label=label)
    ax.set(xlim=(0.30, -0.30), ylim=(-0.24, 0.24), aspect="equal", xticks=[], yticks=[])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.02), ncols=2, fontsize=8.5,
              frameon=False, handletextpad=0.1, columnspacing=1.0)


def _worker(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames, source, target, rays, cell, origin = args
    fig = plt.figure(figsize=SIZE, dpi=DPI, facecolor="white")
    for k, frame in frames:
        _draw(fig, frame, plt.imread(f"{source}/{k:05d}.png"), rays, cell, origin)
        fig.savefig(f"{target}/{k:05d}.png")


def render_dashboard(sim, output, camera: Camera | None = None, fps: int = 15,
                     speed: float = 1.0) -> Path:
    """Write the four-panel video as an .mp4 or .gif."""
    if not sim.views:
        raise ValueError("needs a simulation with record=True and vision=True")
    frames = frames_from_log(sim.log, fps=fps, speed=speed)
    times = sim.log["t"][0] + np.arange(len(frames)) * speed / fps
    data = list(enumerate(_collect(sim, times)))
    workers = min(os.cpu_count() or 1, 8)
    with tempfile.TemporaryDirectory() as raw, tempfile.TemporaryDirectory() as done:
        render_images(sim.scene, frames, raw, camera, size=(800, 480))
        jobs = [(data[k::workers], raw, done, sim.camera.cfg.rays, sim.map.cfg.cell,
                 sim.map.cfg.origin) for k in range(workers)]
        with mp.get_context("spawn").Pool(workers) as pool:
            pool.map(_worker, jobs)
        return encode(done, output, fps)
