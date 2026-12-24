"""Reproducible benchmarks. Every number in the README comes from here."""

from __future__ import annotations

import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .controller import ControllerConfig
from .delivery import Delivery
from .mission import Mission
from .model import Block, Item, Obstacle, Ramp, SoftGround, Stone
from .realism import Reality
from .sim import Push, Simulation
from .walking.gait import straight_steps

os.environ.setdefault("OMP_NUM_THREADS", "1")

# Scenes and robots that were never used for tuning or debugging. Whenever a benchmark leads to a
# change of the controller or the simulation, move on to new ones.
FIRST_SEED = 7000
FIRST_PUSHED_ROBOT = 3000
MODES = ("preview", "mpc", "mpc_steps", "full", "rl")
DIRECTIONS = np.arange(8) * 45  # degrees, 0 = forward, 90 = robot's left
PUSH_TIMES = tuple(2.30 + 0.105 * k for k in range(8))  # spread over a full stride, both legs
PUSH_DURATION = 0.1
RECOVERY = 3.0  # seconds the robot must stay up after the push


def _pool(fn, jobs, workers=None):
    workers = workers or os.cpu_count() or 1
    if workers == 1:
        return [fn(j) for j in jobs]
    with get_context("spawn").Pool(workers) as pool:
        out = []
        for job, result in zip(jobs, pool.imap(fn, jobs), strict=True):
            out.append(result)
            if isinstance(result, dict):  # a long run: show how it is going
                ok = result.get("completed", result.get("delivered"))
                word = "ok" if ok else "FELL" if result["fallen"] else "MISSED"
                print(f"  {len(out)}/{len(jobs)} {job} {word}", file=sys.stderr, flush=True)
        return out


# ------------------------------------------------------------------- push recovery
def push_simulation(mode: str, impulse: float, direction: float, when: float,
                    record: bool = False, robot: int | None = None) -> tuple[Simulation, bool]:
    """Walk forward, get shoved on the torso, stay up (or not).

    ``robot`` is the seed of a random, imperfect robot; None is the ideal one.
    """
    a = np.deg2rad(direction)
    force = impulse / PUSH_DURATION * np.array([np.cos(a), np.sin(a)])
    push = Push(when, PUSH_DURATION, tuple(force))
    reality = None if robot is None else Reality.sample(robot)
    if mode == "rl":
        sim = Simulation(controller="rl", pushes=[push], record=record, reality=reality)
        sim.ctrl.command[0] = 0.5  # tracks about 0.4 m/s, like the classical gait
    else:
        config = ControllerConfig() if reality is None else ControllerConfig.robust()
        config.balance = mode
        sim = Simulation(config=config, pushes=[push], record=record, reality=reality)
        sim.ctrl.follow(straight_steps(1.6, 0.2))
    return sim, sim.run(when + PUSH_DURATION + RECOVERY)


def _push_trial(job):
    *push, robot = job
    return push_simulation(*push, robot=robot)[1]


def push_recovery(modes=MODES, impulses=(5, 10, 15, 20), times=PUSH_TIMES, workers=None,
                  realistic: bool = False) -> dict:
    cases = [(float(d), t) for d in DIRECTIONS for t in times]
    jobs = [(m, float(j), d, t, FIRST_PUSHED_ROBOT + k if realistic else None)
            for m in modes for j in impulses for k, (d, t) in enumerate(cases)]
    ok = np.array(_pool(_push_trial, jobs, workers), dtype=float)
    ok = ok.reshape(len(modes), len(impulses), len(DIRECTIONS), len(times))
    return {
        "impulses_Ns": list(impulses),
        "directions_deg": DIRECTIONS.tolist(),
        "trials_per_cell": len(DIRECTIONS) * len(times),
        "survival": {m: ok[i].mean((1, 2)).tolist() for i, m in enumerate(modes)},
        "survival_by_direction": {m: ok[i].mean(2).tolist() for i, m in enumerate(modes)},
    }


# ------------------------------------------------------------------------- walking
def walking(distance: float = 2.0) -> dict:
    sim = Simulation(record=True)
    wall = time.perf_counter()
    ok = sim.walk(straight_steps(distance, 0.2))
    wall = time.perf_counter() - wall
    log = {k: np.array(v) for k, v in sim.log.items() if k != "footholds"}
    err = np.linalg.norm(log["com"][:, :2] - log["com_ref"], axis=1)
    feet = [sim.robot.sole(s)[0][:2] for s in ("left", "right")]
    power = np.abs(log["tau"] * log["qvel"][:, 6:]).sum(1)
    travelled = log["com"][-1, 0] - log["com"][0, 0]
    dt = sim.scene.timestep
    return {
        "completed": ok,
        "distance_m": float(travelled),
        "duration_s": sim.time,
        "final_position_error_m": float(np.linalg.norm(np.mean(feet, 0) - [distance, 0.0])),
        "com_tracking_rms_m": float(np.sqrt((err**2).mean())),
        "peak_torque_fraction": float((np.abs(log["tau"]) / sim.robot.tau_max).max()),
        "mechanical_cost_of_transport": float(
            power.sum() * dt / (sim.robot.mass * 9.81 * travelled)),
        "real_time_factor": float(sim.time / wall),
        "qp_failures": sim.ctrl.wbc.failures + sim.ctrl.mpc.failures,
    }


# ------------------------------------------------------------------------ missions
def random_mission(seed: int, n_targets: int = 2):
    """Targets on pedestals plus low and tall clutter, never on top of the robot."""
    rng = np.random.default_rng(seed)
    targets, obstacles = [], []
    x = 0.0
    for _ in range(n_targets):
        x += rng.uniform(1.3, 1.8)
        t = np.array([x, rng.uniform(-0.8, 0.8), rng.uniform(0.80, 1.10)])
        targets.append(t)
        obstacles.append(Obstacle(t[0], t[1], 0.05, t[2] - 0.10))
    for _ in range(200):
        if len(obstacles) >= n_targets + 4:
            break
        p = np.array([rng.uniform(0.6, x), rng.uniform(-1.0, 1.0)])
        tall = rng.random() < 0.4
        gap = 0.75 if tall else 0.55
        if all(np.hypot(p[0] - o.x, p[1] - o.y) > gap for o in obstacles):
            obstacles.append(Obstacle(p[0], p[1], rng.uniform(0.06, 0.13), 0.9 if tall else 0.08))
    return targets, obstacles


def random_course(seed: int):
    """Terrain to cross with a target behind it: a staircase up and down (even seeds) or a
    field of slabs of random height (odd seeds). Returns targets, obstacles and blocks."""
    rng = np.random.default_rng(seed)
    x, half_width, blocks = rng.uniform(0.5, 0.8), 1.4, []
    if seed % 2 == 0:
        rise, tread, n = rng.uniform(0.03, 0.08), rng.uniform(0.30, 0.40), int(rng.integers(2, 4))
        levels = [*range(1, n), *[n] * int(rng.integers(2, 4)), *range(n - 1, 0, -1)]
        for k in levels:
            blocks.append(Block(x + tread / 2, 0.0, tread / 2, half_width, k * rise))
            x += tread
    else:
        size = rng.uniform(0.35, 0.45)
        for _ in range(4):
            for k in range(6):
                height = rng.uniform(0.0, 0.06)
                if height > 0.01:
                    blocks.append(Block(x + size / 2, (k - 2.5) * size, size / 2, size / 2, height))
            x += size
    target = np.array([x + rng.uniform(0.8, 1.0), rng.uniform(-0.4, 0.4), rng.uniform(0.85, 1.1)])
    return [target], [Obstacle(target[0], target[1], 0.05, target[2] - 0.10)], blocks


GROUNDS = "ramp", "stones", "soft"


def random_ground(seed: int, kind: str | None = None):
    """Ground that is not flat and hard: a ramp up and down, loose stones, or a soft patch (by
    default one after the other by seed). Returns targets, obstacles and ``Scene`` fields."""
    kind = kind or GROUNDS[seed % 3]
    rng = np.random.default_rng([seed, 9])
    x, half_width, ground = rng.uniform(0.5, 0.8), 1.4, {}
    if kind == "ramp":
        top, slope, flat = rng.uniform(0.08, 0.18), np.tan(np.deg2rad(rng.uniform(5, 12))), 0.6
        run = top / slope
        ground["ramps"] = [Ramp(x + run / 2, 0.0, run / 2, half_width, 0.0, top),
                           Ramp(x + 1.5 * run + flat, 0.0, run / 2, half_width, top, 0.0)]
        ground["blocks"] = [Block(x + run + flat / 2, 0.0, flat / 2, half_width, top)]
        x += 2 * run + flat
    elif kind == "stones":
        length, stones = 1.5, []
        spots = rng.uniform((x, -0.8), (x + length, 0.8), (400, 2))
        for p in spots:
            size = rng.uniform((0.012, 0.010, 0.004), (0.040, 0.028, 0.014))
            if all(np.hypot(p[0] - s.x, p[1] - s.y) > size[0] + s.size[0] for s in stones):
                stones.append(Stone(*p, tuple(size), rng.uniform(0, np.pi)))
            if len(stones) == 60:
                break
        ground["stones"] = stones
        x += length
    else:
        length = 1.8
        ground["soft"] = [SoftGround(x + length / 2, 0.0, length / 2, half_width,
                                     rng.uniform(0.03, 0.05),
                                     20e3 * 6 ** rng.uniform())]  # sinks 3 to 17 mm
        x += length
    target = np.array([x + rng.uniform(0.8, 1.0), rng.uniform(-0.4, 0.4), rng.uniform(0.85, 1.1)])
    return [target], [Obstacle(target[0], target[1], 0.05, target[2] - 0.10)], ground


def random_delivery(seed: int):
    """An object on one stand, an empty stand elsewhere, and clutter around them."""
    rng = np.random.default_rng([seed, 5])
    a = np.array([rng.uniform(1.0, 1.5), rng.uniform(-0.6, 0.6), rng.uniform(0.75, 0.95)])
    angle = rng.uniform(-0.9, 0.9)
    b = a[:2] + rng.uniform(1.3, 1.8) * np.array([np.cos(angle), np.sin(angle)])
    b = np.append(b, rng.uniform(0.75, 0.95))
    obstacles = [Obstacle(p[0], p[1], 0.07, p[2]) for p in (a, b)]
    for _ in range(200):
        if len(obstacles) >= 5:
            break
        p = np.array([rng.uniform(0.6, b[0]), rng.uniform(-1.2, 1.2)])
        if all(np.hypot(p[0] - o.x, p[1] - o.y) > 0.6 for o in obstacles):
            obstacles.append(Obstacle(p[0], p[1], rng.uniform(0.06, 0.12), 0.08))
    item = Item(*a, radius=rng.uniform(0.028, 0.036), height=rng.uniform(0.16, 0.20),
                mass=rng.uniform(0.2, 0.6))
    return item, b, obstacles


def _mission_trial(job) -> dict:
    kind, seed, realistic, vision = job
    blocks = ground = None
    if kind == "course":
        targets, obstacles, blocks = random_course(seed)
    elif kind in GROUNDS:
        targets, obstacles, ground = random_ground(seed, kind)
    else:
        targets, obstacles = random_mission(seed)
    mission = Mission(targets, obstacles, blocks=blocks, ground=ground, vision=vision,
                      reality=Reality.sample(seed) if realistic else None)
    r = mission.run()
    return {
        "seed": seed, "completed": r.completed, "fallen": r.fallen, "time_s": r.time,
        "targets_touched": sum(x.success for x in r.reaches), "targets": len(targets),
        "palm_errors_m": [x.error for x in r.reaches if np.isfinite(x.error)],
        "footsteps": sum(x.footsteps for x in r.reaches),
    }


def missions(n: int = 24, workers=None, first_seed: int = FIRST_SEED, realistic: bool = False,
             vision: bool = False, kind: str = "clutter") -> dict:
    jobs = [(kind, s, realistic, vision) for s in range(first_seed, first_seed + n)]
    trials = _pool(_mission_trial, jobs, workers)
    errors = np.array([e for t in trials for e in t["palm_errors_m"]])
    return {
        "missions": n,
        "completed": sum(t["completed"] for t in trials),
        "falls": sum(t["fallen"] for t in trials),
        "targets_touched": sum(t["targets_touched"] for t in trials),
        "targets": sum(t["targets"] for t in trials),
        "footsteps": sum(t["footsteps"] for t in trials),
        "palm_error_median_m": float(np.median(errors)) if len(errors) else None,
        "palm_error_max_m": float(errors.max()) if len(errors) else None,
        "trials": trials,
    }


def terrain(workers=None) -> dict:
    """Stairs, slabs and clutter that the robot only knows from its own depth camera."""
    return {
        "courses": missions(workers=workers, vision=True, kind="course"),
        "courses_random_robots": missions(workers=workers, vision=True, kind="course",
                                          realistic=True),
        "clutter_random_robots": missions(workers=workers, vision=True, realistic=True),
    }


def grounds(workers=None) -> dict:
    """Ramps, loose stones and soft patches. The camera sees them but not that they give way."""
    return {f"{kind}{suffix}": missions(workers=workers, vision=True, kind=kind,
                                        realistic=bool(suffix))
            for kind in GROUNDS for suffix in ("", "_random_robots")}


def _delivery_trial(job) -> dict:
    seed, realistic, vision = job
    item, destination, obstacles = random_delivery(seed)
    r = Delivery(item, destination, obstacles, vision=vision,
                 reality=Reality.sample(seed) if realistic else None).run()
    done = np.isfinite(r.error)
    return {"seed": seed, "grasped": r.grasped, "delivered": r.delivered, "fallen": r.fallen,
            "time_s": r.time, "hand": r.side, "footsteps": r.footsteps,
            "error_m": r.error if done else None, "tilt_deg": r.tilt if done else None}


def deliveries(n: int = 24, workers=None, first_seed: int = FIRST_SEED, realistic: bool = False,
               vision: bool = False) -> dict:
    jobs = [(s, realistic, vision) for s in range(first_seed, first_seed + n)]
    trials = _pool(_delivery_trial, jobs, workers)
    errors = [t["error_m"] for t in trials if t["delivered"]]
    return {
        "deliveries": n,
        "grasped": sum(t["grasped"] for t in trials),
        "delivered": sum(t["delivered"] for t in trials),
        "falls": sum(t["fallen"] for t in trials),
        "placement_error_median_m": float(np.median(errors)) if errors else None,
        "placement_error_max_m": float(max(errors)) if errors else None,
        "trials": trials,
    }


def delivery(workers=None) -> dict:
    """Pick up an object, carry it through clutter and set it down."""
    return {
        "ideal": deliveries(workers=workers),
        "random_robots": deliveries(workers=workers, realistic=True),
        "random_robots_camera": deliveries(workers=workers, realistic=True, vision=True),
    }


def realism(workers=None) -> dict:
    """The same tests on random robots, with estimated state, delays and noise."""
    pushes = push_recovery(("full", "rl"), workers=workers, realistic=True)
    return {"push": pushes, "missions": missions(workers=workers, realistic=True)}


def save(name: str, data: dict, out="results") -> Path:
    path = Path(out) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    return path
