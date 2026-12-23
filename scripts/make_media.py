"""Regenerate the README figures and videos from results/ and fresh simulations.

    MUJOCO_GL=egl python scripts/make_media.py [push walk mission shove course grounds
                                                 delivery scenes robots]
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


def _dashboard(name, sim, camera, clip):
    """Full video as .mp4, and seconds ``clip`` of it as a small .gif for the README."""
    import subprocess

    import imageio_ffmpeg

    from g1loco.dashboard import render_dashboard

    full = render_dashboard(sim, OUT / f"{name}.mp4", camera)
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-ss", str(clip[0]), "-to",
        str(clip[1]), "-i", str(full), "-vf",
        "setpts=PTS/1.5,fps=8,scale=960:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=none",
        str(OUT / f"{name}.gif")], check=True)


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
    _dashboard("course", m.sim, Camera(azimuth=125, elevation=-14, distance=3.0), (1, 17))


def _crossing(kind, seed):
    from g1loco.bench import random_ground
    from g1loco.mission import Mission
    from g1loco.realism import Reality

    targets, obstacles, ground = random_ground(seed, kind)
    m = Mission(targets, obstacles, ground=ground, vision=True, record=True,
                reality=Reality.sample(seed))
    assert m.run().completed
    return m.sim


def grounds_video(ramp=45, stones=25, soft=35, fps=15):
    """Three random imperfect robots on a ramp, on loose stones and on a soft patch: side by
    side, and one full video each with what the robot sees."""
    import tempfile
    from pathlib import Path

    from PIL import Image, ImageDraw, ImageFont

    from g1loco.bench import random_ground
    from g1loco.dashboard import render_dashboard
    from g1loco.render import Camera, encode, frames_from_log, render_images

    slope = np.degrees(random_ground(ramp, "ramp")[2]["ramps"][0].angle)
    stiffness = random_ground(soft, "soft")[2]["soft"][0].stiffness
    sink = 1e3 * 35 * 9.81 / stiffness
    titles = [f"Ramp, {slope:.0f} degrees", "60 loose stones",
              f"Soft ground, sinks {sink:.0f} mm"]
    font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf", 17)
    size = (416, 400)
    with tempfile.TemporaryDirectory() as folder:
        folder, clips = Path(folder), []
        for k, (kind, seed) in enumerate((("ramp", ramp), ("stones", stones), ("soft", soft))):
            sim, view = _crossing(kind, seed), dict(azimuth=125, elevation=-14)
            render_dashboard(sim, OUT / f"{kind}.mp4", Camera(distance=3.0, **view))
            part = folder / str(k)
            part.mkdir()
            render_images(sim.scene, frames_from_log(sim.log, fps=fps, speed=1.5), part,
                          Camera(distance=2.7, **view), size=size)
            clips.append(sorted(part.glob("*.png")))
        joined = folder / "joined"
        joined.mkdir()
        for i in range(max(map(len, clips))):
            image = Image.new("RGB", (3 * size[0] + 8, size[1]), "white")
            for k, (clip, title) in enumerate(zip(clips, titles, strict=True)):
                image.paste(Image.open(clip[min(i, len(clip) - 1)]), (k * (size[0] + 4), 0))
                ImageDraw.Draw(image).text((k * (size[0] + 4) + 12, 10), title, INK, font)
            image.save(joined / f"{i:05d}.png")
        encode(joined, OUT / "grounds.mp4", fps)
        for path in sorted(joined.glob("*.png"))[1::2]:  # a smaller .gif for the README
            path.unlink()
        for i, path in enumerate(sorted(joined.glob("*.png"))):
            Image.open(path).resize((900, 288), Image.LANCZOS).save(path)
            path.rename(joined / f"{i:05d}.png")
        encode(joined, OUT / "grounds.gif", fps / 2)


def delivery_video(seed=1):
    from g1loco.bench import random_delivery
    from g1loco.delivery import Delivery
    from g1loco.realism import Reality
    from g1loco.render import Camera

    m = Delivery(*random_delivery(seed), record=True, vision=True, reality=Reality.sample(seed))
    assert m.run(verbose=True).delivered
    _dashboard("delivery", m.sim, Camera(azimuth=140, elevation=-18, distance=2.4), (3, 30))


def _still(scene, look, distance, size=(480, 330)):
    import mujoco

    from g1loco.model import Robot, build_model

    m = build_model(scene)
    m.vis.quality.shadowsize, m.vis.map.shadowclip = 4096, 3.0  # no speckled floor
    d = mujoco.MjData(m)
    robot = Robot(build_model(scene, controlled=True))
    joints = [m.joint(n).qposadr[0] for n in robot.joint_names]
    d.qpos[np.r_[0:7, joints]] = robot.standing_qpos()
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, distance, 125, -28
    with mujoco.Renderer(m, size[1], size[0]) as r:
        r.update_scene(d, cam)
        return r.render()


def scenes_figure(seeds=(3000, 3001, 3002, 3003)):
    """The first benchmark scenes of each kind."""
    from g1loco.bench import random_course, random_delivery, random_ground, random_mission
    from g1loco.model import Scene

    rows = []
    for seed in seeds:
        targets, obstacles = random_mission(seed)
        rows.append(Scene(obstacles=obstacles, targets=[np.array(t) for t in targets]))
    for seed in seeds:
        targets, obstacles, blocks = random_course(seed)
        rows.append(Scene(obstacles=obstacles, blocks=blocks,
                          targets=[np.array(t) for t in targets]))
    for seed in seeds:
        targets, obstacles, ground = random_ground(seed + 2000)
        rows.append(Scene(obstacles=obstacles, targets=targets, **ground))
    for seed in seeds:
        item, _, obstacles = random_delivery(seed)
        rows.append(Scene(obstacles=obstacles, items=[item], hands=True))
    names = ("missions: touch the green points", "terrain: stairs or slabs",
             "grounds: ramps, loose stones or soft patches (green)",
             "delivery: bring the blue can to the other tall stand")
    fig, axes = plt.subplots(4, len(seeds), figsize=(12, 10.1), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.10, rect=(0, 0, 1, 0.97))
    for k, (ax, scene) in enumerate(zip(axes.flat, rows, strict=True)):
        ax.imshow(_still(scene, (1.7, 0, 0.4), 5.0))
        ax.axis("off")
        row, column = divmod(k, len(seeds))
        ax.set_title(f"Seed {seeds[column] + 2000 * (row == 2)}", fontsize=9, color=MUTED)
        if column == 0:
            ax.text(0, 1.15, names[row].capitalize(), transform=ax.transAxes, fontsize=11,
                    weight="bold").set_in_layout(False)
    fig.savefig(OUT / "scenes.png")


def robots_figure(seeds=range(3000, 3024)):
    """How the 24 benchmark robots differ from the one the controller believes in."""
    import mujoco

    from g1loco.model import build_model
    from g1loco.realism import Hardware, Reality

    nominal = build_model()
    rows = {k: [] for k in ("Total mass error (kg)", "Sole friction coefficient",
                            "Sensor + command delay (ms)", "Motor lag (ms)",
                            "Balance point error (mm)", "Largest motor strength error (%)")}
    d = mujoco.MjData(nominal)
    d.qpos[2] = 1.0
    mujoco.mj_forward(nominal, d)
    com = d.subtree_com[1].copy()
    for seed in seeds:
        r, m = Reality.sample(seed), build_model()
        r.perturb(m)
        d = mujoco.MjData(m)
        d.qpos[2] = 1.0
        mujoco.mj_forward(m, d)
        n = m.nu
        strength = Hardware(m, r, np.arange(7, 7 + n), np.arange(6, 6 + n),
                            np.arange(n)).strength
        soles = m.geom_priority > 0
        for key, value in zip(rows, (
                m.body_mass.sum() - nominal.body_mass.sum(), m.geom_friction[soles, 0][0],
                2 * (r.sensor_delay + r.command_delay), 1000 * r.motor_lag,
                1000 * np.linalg.norm(d.subtree_com[1][:2] - com[:2]),
                100 * np.abs(strength - 1).max()), strict=True):
            rows[key].append(value)
    ideal = (0, 0.6, 0, 0, 0, 0)
    fig, axes = plt.subplots(2, 3, figsize=(10, 4.2), layout="constrained")
    for ax, (key, values), zero in zip(axes.flat, rows.items(), ideal, strict=True):
        ax.bar(range(len(values)), np.array(values) - zero, bottom=zero, color=BLUE, width=0.7)
        ax.axhline(zero, color=INK, lw=1)
        ax.set_title(key, fontsize=10)
        ax.set(xticks=[0, 23], xticklabels=["robot 3000", "robot 3023"])
        ax.grid(axis="x", visible=False)
    fig.suptitle("The 24 random robots of the benchmarks. Black line: what the controller "
                 "assumes", fontsize=11, x=0.01, ha="left")
    fig.savefig(OUT / "robots.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {"push": push_figure, "walk": walk_figure, "mission": mission_video,
            "shove": shove_video, "course": course_video,
            "grounds": grounds_video, "delivery": delivery_video,
            "scenes": scenes_figure, "robots": robots_figure}
    for name in sys.argv[1:] or jobs:
        jobs[name]()
