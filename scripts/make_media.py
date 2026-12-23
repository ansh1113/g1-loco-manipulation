"""Regenerate the README figures and videos from results/ and fresh simulations.

    MUJOCO_GL=egl python scripts/make_media.py [push walk mission shove course delivery]
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from g1loco.geometry import rect
from g1loco.model import FOOT_HALF_LENGTH

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "media"
INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "savefig.dpi": 160,
})


def push_figure():
    data = json.loads((ROOT / "results" / "push.json").read_text())
    series = [
        ("full", "This project: MPC + steps + timing", BLUE, "o"),
        ("mpc_steps", "MPC + steps", AQUA, "s"),
        ("mpc", "MPC, fixed steps", YELLOW, "^"),
        ("preview", "ZMP preview only", MAGENTA, "D"),
        ("rl", "Unitree pretrained RL policy", ORANGE, "v"),
    ]
    x = data["impulses_Ns"]
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for key, label, color, marker in series:
        y = 100 * np.array(data["survival"][key])
        ax.plot(x, y, color=color, marker=marker, ms=8, mec="white", mew=1.5, label=label,
                clip_on=False, zorder=3)
    ax.set(xticks=x, ylim=(0, 100), xlabel="Push impulse on the torso (N·s, over 0.1 s)",
           ylabel="Pushes survived (%)")
    ax.set_title(f"Push recovery while walking ({data['trials_per_cell']} pushes per point: "
                 "8 directions, 8 moments in the stride)", pad=14)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(OUT / "push_recovery.png")


def walk_figure():
    from g1loco.sim import Simulation
    from g1loco.walking.gait import straight_steps

    sim = Simulation(record=True)
    sim.walk(straight_steps(1.2, 0.2))
    log = {k: np.array(v) for k, v in sim.log.items() if k != "footholds"}
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5.6), layout="constrained",
                               height_ratios=(1, 1.1))
    for k, c in enumerate(sim.ctrl.gait.contacts):
        r = rect(c.xy, c.yaw, FOOT_HALF_LENGTH, 0.03)
        a.add_patch(plt.Polygon(r, facecolor="#efefef", edgecolor=BASE, lw=1))
        if k >= 2:
            a.annotate(str(k - 1), (c.x, c.y + np.sign(c.y) * 0.052), ha="center", va="center",
                       fontsize=8, color=MUTED)
    a.plot(*log["zmp"].T, color=ORANGE, lw=1.2, label="Measured ZMP")
    a.plot(*log["com"][:, :2].T, color=BLUE, label="Centre of mass")
    a.set(aspect="equal", xlabel="x (m)", ylabel="y (m)", ylim=(-0.2, 0.2))
    a.set_title("Top view: the ZMP visits each stance foot, the centre of mass weaves between")
    a.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    t = log["t"]
    b.plot(t, 100 * log["zmp"][:, 1], color=ORANGE, lw=1.2, label="Measured ZMP")
    b.plot(t, 100 * log["com"][:, 1], color=BLUE, label="Centre of mass")
    b.set(xlabel="Time (s)", ylabel="Lateral position (cm)", xlim=(0, t[-1]))
    b.set_title("The centre of mass starts to shift before each step (preview)")
    b.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(OUT / "walk_zmp.png")


def mission_video():
    from g1loco.cli import _demo_mission
    from g1loco.mission import Mission
    from g1loco.render import Camera, frames_from_log, render_video

    m = Mission(*_demo_mission(), record=True)
    assert m.run(verbose=True).completed
    cam = Camera(azimuth=125, elevation=-20, distance=3.2)
    render_video(m.sim.scene, frames_from_log(m.sim.log), OUT / "mission.mp4", cam)
    render_video(m.sim.scene, frames_from_log(m.sim.log, fps=12, speed=2.0), OUT / "mission.gif",
                 cam, size=(560, 336), fps=12)


def shove_video(impulse=12.0, direction=90.0, when=2.44):
    from g1loco.bench import push_simulation
    from g1loco.render import Camera, frames_from_log, render_video

    cam = Camera(azimuth=150, elevation=-14, distance=2.8)
    for mode in ("mpc", "full"):
        sim, ok = push_simulation(mode, impulse, direction, when, record=True)
        print(mode, "recovered" if ok else "fell")
        frames = frames_from_log(sim.log, fps=15, speed=0.75, start=1.6, end=4.6)
        frames += [frames[-1]] * (60 - len(frames))
        render_video(sim.scene, frames, OUT / f"push_{mode}.gif", cam, size=(420, 336), fps=15)


def _videos(name, sim, camera, speed=2.0):
    from g1loco.render import frames_from_log, render_video

    render_video(sim.scene, frames_from_log(sim.log), OUT / f"{name}.mp4", camera)
    render_video(sim.scene, frames_from_log(sim.log, fps=12, speed=speed), OUT / f"{name}.gif",
                 camera, size=(480, 336), fps=12)


def course_video(seed=4):
    """A random imperfect robot on stairs that only its camera sees."""
    from g1loco.bench import random_course
    from g1loco.mission import Mission
    from g1loco.realism import Reality
    from g1loco.render import Camera

    targets, obstacles, blocks = random_course(seed)
    m = Mission(targets, obstacles, blocks=blocks, vision=True, record=True,
                reality=Reality.sample(seed))
    assert m.run(verbose=True).completed
    _videos("course", m.sim, Camera(azimuth=125, elevation=-14, distance=3.0))


def delivery_video(seed=1):
    from g1loco.bench import random_delivery
    from g1loco.delivery import Delivery
    from g1loco.realism import Reality
    from g1loco.render import Camera

    m = Delivery(*random_delivery(seed), record=True, reality=Reality.sample(seed))
    assert m.run(verbose=True).delivered
    _videos("delivery", m.sim, Camera(azimuth=140, elevation=-18, distance=2.4))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"push": push_figure, "walk": walk_figure, "mission": mission_video,
            "shove": shove_video, "course": course_video, "delivery": delivery_video}
    for name in sys.argv[1:] or jobs:
        jobs[name]()
