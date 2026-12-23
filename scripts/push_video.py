"""Video of seven shoves, side by side with Unitree's RL policy and explained on screen.

    MUJOCO_GL=egl python scripts/push_video.py

The shoves all come at the same moment of the stride and were chosen before looking at who
survives them. All 64 shoves per strength are in results/push.json.
"""

import json
import multiprocessing as mp
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from g1loco.bench import PUSH_DURATION, PUSH_TIMES, push_simulation
from g1loco.geometry import rect
from g1loco.model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH
from g1loco.render import Camera, encode, frames_from_log, render_images

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "media"
WHEN = PUSH_TIMES[2]
SHOVES = [(10, 180, "backward"), (10, 90, "to its left"), (15, 0, "forward"),
          (15, 270, "to its right"), (20, 135, "backward and to its left"),
          (20, 90, "to its left"), (20, 270, "to its right")]
IN_GIF = (3, 4, 6)  # one of each kind: sideways, diagonal, and one it does not survive
BEFORE, AFTER, SPEED, FPS = 0.7, 2.5, 0.7, 20
INK, MUTED, BASE, FAINT = "#191919", "#666666", "#c2c2c2", "#efefef"
LEFT, RIGHT, SHOVE = "#257de0", "#f47230", "#c62828"
NAMES = {"full": "This project", "rl": "Unitree's RL policy"}


def landings(log) -> list:
    """(time, side, x, y, yaw) of every touchdown."""
    stance, out = np.array(log["stance"]), []
    for side in (0, 1):
        for k in np.flatnonzero(~stance[:-1, side] & stance[1:, side]):
            x, y, _, yaw = log["feet"][min(k + 40, len(stance) - 1)][side]
            out.append((log["t"][k + 1], side, x, y, yaw))
    return sorted(out)


def draw(args) -> None:
    clip, frames, raw, done, first, score, table = args
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor="white")
    impulse, direction, words = SHOVES[clip["n"]]
    a = np.deg2rad(direction)
    push = np.array([np.cos(a), np.sin(a)])
    for k in frames:
        now = WHEN - BEFORE + k * SPEED / FPS
        fig.clear()
        fig.text(0.02, 0.955, f"Shove {clip['n'] + 1} of {len(SHOVES)}: {impulse} N·s {words}",
                 fontsize=20, weight="bold", color=INK, va="center")
        fig.text(0.98, 0.955, f"Same shove at the same moment for both. {SPEED}× speed",
                 fontsize=11, color=MUTED, ha="right", va="center")
        for j, mode in enumerate(NAMES):
            ax = fig.add_axes([0.02 + 0.485 * j, 0.37, 0.475, 0.53])
            ax.imshow(plt.imread(f"{raw}/{mode}/{k:05d}.png"), aspect="auto")
            ax.axis("off")
            fell = clip["fell"][mode]
            text, color = "Walking", INK
            if WHEN <= now < WHEN + 0.35:
                text, color = "Shoved", SHOVE
            elif now >= WHEN + 0.35:
                text = "Catching itself"
                if fell is not None and now >= fell - 0.25:
                    text, color = "Falls", SHOVE
                elif fell is None and now > WHEN + 1.7:
                    text = "Still walking"
            ax.text(0.02, 0.94, NAMES[mode], transform=ax.transAxes, fontsize=14, color=INK,
                    weight="bold", va="center")
            ax.text(0.98, 0.94, text, transform=ax.transAxes, fontsize=14, color=color,
                    weight="bold", ha="right", va="center")

        ax = fig.add_axes([0.02, 0.05, 0.50, 0.26])
        fig.text(0.02, 0.325, "This project's footsteps, from above", fontsize=12, color=INK)
        for t, _, x, y, yaw in clip["plan"]:
            if t > WHEN - BEFORE - 0.6:
                ax.add_patch(plt.Polygon(rect((x, y), yaw, FOOT_HALF_LENGTH, FOOT_HALF_WIDTH),
                                         fill=False, ec=BASE, lw=1.5))
        for t, side, x, y, yaw in clip["steps"]:
            if WHEN - BEFORE - 0.6 < t <= now:
                ax.add_patch(plt.Polygon(rect((x, y), yaw, FOOT_HALF_LENGTH, FOOT_HALF_WIDTH),
                                         color=(LEFT, RIGHT)[side], alpha=0.75, lw=0))
        com = clip["com"][clip["t"] <= now]
        ax.plot(*com.T, color=INK, lw=1.5)
        if now >= WHEN:
            ax.annotate("", clip["at"] + push * (0.05 + impulse / 90), clip["at"], arrowprops=dict(
                arrowstyle="-|>", color=SHOVE, lw=3, mutation_scale=18))
        ax.set(aspect="equal", xlim=(-0.55, 2.15), ylim=(-0.66, 0.66), xticks=[], yticks=[])
        for s in ax.spines.values():
            s.set_visible(False)
        fig.text(0.02, 0.03, "Grey: where it would have stepped. Colour: where it stepped. "
                 "Black: its centre of mass.", fontsize=10, color=MUTED, va="center")

        fig.text(0.56, 0.325, "What it changed", fontsize=12, color=INK)
        if now >= clip["react"]:
            fig.text(0.56, 0.272, clip["words"], fontsize=13, color=INK, weight="bold", va="center")
        fig.text(0.56, 0.205, "Shoves so far", fontsize=12, color=INK)
        for i, mode in enumerate(NAMES):
            y = 0.155 - 0.045 * i
            fig.text(0.56, y, NAMES[mode], fontsize=11, color=INK, va="center")
            for m in range(len(SHOVES)):
                known = m < clip["n"] or (m == clip["n"] and now > WHEN + 1.7)
                mark = "·" if not known else ("✓" if score[mode][m] else "✗")
                fig.text(0.70 + 0.026 * m, y, mark, fontsize=15, va="center", ha="center",
                         color=SHOVE if mark == "✗" else INK, family="DejaVu Sans")
            fig.text(0.98, y, table[mode], fontsize=11, color=INK, va="center", ha="right")
        fig.text(0.98, 0.205, "All 64 at 20 N·s", fontsize=11, color=MUTED, ha="right")
        fig.savefig(f"{done}/{first + k:05d}.png")


def describe(plan, steps) -> tuple[float, str]:
    """The first touchdown after the shove that differs from the walk without a shove."""
    for new, old in zip([s for s in steps if s[0] > WHEN], [s for s in plan if s[0] > WHEN],
                        strict=False):
        moved = 100 * np.hypot(new[2] - old[2], new[3] - old[3])
        sooner = 1000 * (old[0] - new[0])
        if moved < 3 and abs(sooner) < 20:
            continue
        when = (f"{sooner:.0f} ms sooner" if sooner >= 10 else
                f"{-sooner:.0f} ms later" if sooner <= -10 else "on time")
        side = ("Left", "Right")[new[1]]
        return new[0], f"{side} foot lands {moved:.0f} cm from the plan, {when}"
    return np.inf, ""


def main() -> None:
    survival = json.loads((ROOT / "results" / "push.json").read_text())["survival"]
    table = {m: f"{100 * survival[m][-1]:.0f} % stay up" for m in NAMES}
    count = int((BEFORE + AFTER) * FPS / SPEED)
    calm, _ = push_simulation("full", 0.0, 0.0, WHEN, record=True)
    plan = landings(calm.log)
    runs = [{m: push_simulation(m, float(j), float(d), WHEN, record=True) for m in NAMES}
            for j, d, _ in SHOVES]
    score = {m: [r[m][1] for r in runs] for m in NAMES}
    print(score)
    camera = Camera(azimuth=150, elevation=-14, distance=2.7)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "done").mkdir()
        jobs = []
        for n, run in enumerate(runs):
            for mode, (sim, _) in run.items():
                (tmp / str(n) / mode).mkdir(parents=True)
                frames = frames_from_log(sim.log, FPS, SPEED, WHEN - BEFORE, WHEN + AFTER)[:count]
                frames += [frames[-1]] * (count - len(frames))
                force = max((f["push"] for f in frames), key=np.linalg.norm)
                for k, f in enumerate(frames):  # keep the arrow up long enough to see it
                    if WHEN <= WHEN - BEFORE + k * SPEED / FPS < WHEN + 0.35:
                        frames[k] = f | {"push": force}
                render_images(sim.scene, frames, tmp / str(n) / mode, camera, (608, 382), 2)
            log = run["full"][0].log
            steps, t = landings(log), np.array(log["t"])
            com = np.array(log["com"])[:, :2]
            react, words = describe(plan, steps)
            clip = {"n": n, "plan": plan, "steps": steps, "t": t[::10], "com": com[::10],
                    "at": com[np.searchsorted(t, WHEN + PUSH_DURATION)], "react": react,
                    "words": words,
                    "fell": {m: None if ok else s.log["t"][-1] for m, (s, ok) in run.items()}}
            print(n, words)
            jobs += [(clip, range(k, count, 2), tmp / str(n), tmp / "done", n * count, score,
                      table) for k in range(2)]
        with mp.get_context("spawn").Pool(2) as pool:
            pool.map(draw, jobs, chunksize=1)
        full = encode(tmp / "done", OUT / "push_recovery.mp4", FPS)
    import imageio_ffmpeg

    keep = "+".join(f"between(n,{n * count},{(n + 1) * count - 1})" for n in IN_GIF)
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(full), "-vf",
        f"select='{keep}',setpts=N/{FPS}/TB,fps=8,scale=880:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none",
        str(OUT / "push_recovery.gif")], check=True)


if __name__ == "__main__":
    main()
