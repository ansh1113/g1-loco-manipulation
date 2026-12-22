"""Reproducible benchmarks. Every number in the README comes from here."""

from __future__ import annotations

import json
import os
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .controller import ControllerConfig
from .mission import Mission
from .model import Obstacle
from .sim import Push, Simulation
from .walking.gait import straight_steps

os.environ.setdefault("OMP_NUM_THREADS", "1")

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
        return pool.map(fn, jobs, chunksize=1)


# ------------------------------------------------------------------- push recovery
def push_simulation(mode: str, impulse: float, direction: float, when: float,
                    record: bool = False) -> tuple[Simulation, bool]:
    """Walk forward, get shoved on the torso, stay up (or not)."""
    a = np.deg2rad(direction)
    force = impulse / PUSH_DURATION * np.array([np.cos(a), np.sin(a)])
    push = Push(when, PUSH_DURATION, tuple(force))
    if mode == "rl":
        sim = Simulation(controller="rl", pushes=[push], record=record)
        sim.ctrl.command[0] = 0.5  # tracks about 0.4 m/s, like the classical gait
    else:
        sim = Simulation(config=ControllerConfig(balance=mode), pushes=[push], record=record)
        sim.ctrl.follow(straight_steps(1.6, 0.2))
    return sim, sim.run(when + PUSH_DURATION + RECOVERY)


def _push_trial(job):
    return push_simulation(*job)[1]


def push_recovery(modes=MODES, impulses=(5, 10, 15, 20), times=PUSH_TIMES, workers=None) -> dict:
    jobs = [(m, float(j), float(d), t) for m in modes for j in impulses
            for d in DIRECTIONS for t in times]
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


def _mission_trial(seed: int) -> dict:
    targets, obstacles = random_mission(seed)
    mission = Mission(targets, obstacles)
    r = mission.run()
    return {
        "seed": seed, "completed": r.completed, "fallen": r.fallen, "time_s": r.time,
        "targets_touched": sum(x.success for x in r.reaches), "targets": len(targets),
        "palm_errors_m": [x.error for x in r.reaches if np.isfinite(x.error)],
        "footsteps": sum(x.footsteps for x in r.reaches),
    }


def missions(n: int = 24, workers=None, first_seed: int = 200) -> dict:
    trials = _pool(_mission_trial, range(first_seed, first_seed + n), workers)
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


def save(name: str, data: dict, out="results") -> Path:
    path = Path(out) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1) + "\n")
    return path
