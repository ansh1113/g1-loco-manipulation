"""Command line entry point: ``g1loco <command>``."""

from __future__ import annotations

import argparse
import json


def _demo_mission():
    from .model import Obstacle

    targets = [(1.9, 0.35, 0.95), (3.2, -0.5, 1.05)]
    obstacles = [Obstacle(0.9, 0.0, 0.12, 0.10), Obstacle(2.3, 0.95, 0.12, 1.0),
                 Obstacle(2.1, -0.55, 0.10, 0.10)]
    obstacles += [Obstacle(x, y, 0.05, z - 0.1) for x, y, z in targets]
    return targets, obstacles


def _finish(sim, args):
    if getattr(args, "dashboard", None):
        from .dashboard import render_dashboard

        print("rendering", render_dashboard(sim, args.dashboard))
    if args.video:
        from .render import frames_from_log, render_video

        print("rendering", render_video(sim.scene, frames_from_log(sim.log), args.video))


def mission(args):
    from .bench import random_mission
    from .mission import Mission

    targets, obstacles = _demo_mission() if args.seed is None else random_mission(args.seed)
    m = Mission(targets, obstacles, record=bool(args.video))
    result = m.run(verbose=True)
    print("mission completed" if result.completed else "mission failed")
    _finish(m.sim, args)


def walk(args):
    from .sim import Simulation
    from .walking.gait import straight_steps

    sim = Simulation(record=bool(args.video))
    ok = sim.walk(straight_steps(args.distance, args.stride))
    print(f"{'walked' if ok else 'fell after'} {sim.robot.com[0]:.2f} m in {sim.time:.1f} s")
    _finish(sim, args)


def push(args):
    from .bench import push_simulation

    sim, ok = push_simulation(args.mode, args.impulse, args.direction, args.time,
                              record=bool(args.video))
    dv = args.impulse / sim.robot.mass
    print(f"{args.mode}: {args.impulse:g} N*s (dv = {dv:.2f} m/s) from {args.direction:g} deg: "
          f"{'recovered' if ok else 'fell'}")
    _finish(sim, args)


def course(args):
    from .bench import random_course, random_ground
    from .mission import Mission
    from .realism import Reality

    blocks = ground = None
    if args.ground:
        targets, obstacles, ground = random_ground(args.seed, args.ground)
    else:
        targets, obstacles, blocks = random_course(args.seed)
    m = Mission(targets, obstacles, blocks=blocks, ground=ground, vision=True,
                record=bool(args.video or args.dashboard),
                reality=Reality.sample(args.seed) if args.realistic else None)
    result = m.run(verbose=True)
    print("course completed" if result.completed else "course failed")
    _finish(m.sim, args)


def deliver(args):
    from .bench import random_delivery
    from .delivery import Delivery
    from .realism import Reality

    item, destination, obstacles = random_delivery(args.seed)
    m = Delivery(item, destination, obstacles, vision=bool(args.camera or args.dashboard),
                 record=bool(args.video or args.dashboard),
                 reality=Reality.sample(args.seed) if args.realistic else None)
    print("delivered" if m.run(verbose=True).delivered else "not delivered")
    _finish(m.sim, args)


def bench(args):
    from . import bench as b

    suites = {"walking": b.walking, "push": b.push_recovery, "missions": b.missions,
              "realism": b.realism, "terrain": b.terrain, "grounds": b.grounds,
              "delivery": b.delivery}
    for name in args.suite or suites:
        data = suites[name]()
        print(name, json.dumps({k: v for k, v in data.items() if k != "trials"}, indent=1))
        print("saved", b.save(name, data, args.out))


def main(argv=None):
    p = argparse.ArgumentParser(prog="g1loco", description=__doc__)
    sub = p.add_subparsers(required=True)

    def command(fn, text):
        c = sub.add_parser(fn.__name__, help=text)
        c.set_defaults(fn=fn)
        return c

    c = command(mission, "walk around obstacles and touch every target")
    c.add_argument("--seed", type=int, help="random mission instead of the demo scene")
    c.add_argument("--video", help="write an .mp4 or .gif")
    c = command(walk, "straight-line walk")
    c.add_argument("--distance", type=float, default=2.0)
    c.add_argument("--stride", type=float, default=0.2)
    c.add_argument("--video")
    c = command(push, "shove the robot while it walks")
    c.add_argument("--mode", default="full",
                   choices=["preview", "mpc", "mpc_steps", "full", "rl"])
    c.add_argument("--impulse", type=float, default=12.0, help="N*s")
    c.add_argument("--direction", type=float, default=0.0, help="deg, 0 = forward, 90 = left")
    c.add_argument("--time", type=float, default=2.44)
    c.add_argument("--video")
    c = command(course, "climb stairs or cross slabs that only the depth camera sees")
    c.add_argument("--seed", type=int, default=0, help="even: stairs, odd: slabs")
    c.add_argument("--ground", choices=["ramp", "stones", "soft"], help="instead of stairs")
    c.add_argument("--realistic", action="store_true", help="a random imperfect robot")
    c.add_argument("--video")
    c.add_argument("--dashboard", help="write a video with camera image, map and live data")
    c = command(deliver, "pick up an object, carry it and set it down elsewhere")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--realistic", action="store_true", help="a random imperfect robot")
    c.add_argument("--camera", action="store_true", help="find obstacles with the camera")
    c.add_argument("--video")
    c.add_argument("--dashboard", help="write a video with camera image, map and live data")
    c = command(bench, "run the benchmarks behind the README")
    c.add_argument("suite", nargs="*",
                   help="walking, push, missions, realism, terrain, grounds, delivery "
                        "(default: all)")
    c.add_argument("--out", default="results")

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
