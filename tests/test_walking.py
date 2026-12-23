import numpy as np
import pytest

from g1loco.geometry import convex_hull, halfplanes, polygon_margin, rot_log, rotz
from g1loco.model import SIGN, Obstacle
from g1loco.walking.gait import Footstep, Gait, GaitTiming, straight_steps
from g1loco.walking.mpc import MPCConfig, WalkingMPC
from g1loco.walking.preview import PreviewController
from g1loco.walking.swing import SwingFoot
from g1loco.walking.timing import TimingConfig, best_remaining_time

HEIGHT = 0.665
FEET = {s: Footstep(s, 0.0, SIGN[s] * 0.11) for s in ("left", "right")}


def make_gait(distance=0.8, **timing):
    return Gait(FEET, straight_steps(distance, 0.2), GaitTiming(**timing))


def test_preview_tracks_zmp_and_anticipates():
    pc = PreviewController(HEIGHT)
    ref = np.zeros((600, 1))
    ref[300:] = 0.1
    com, _, _, zmp = pc.generate(ref)
    assert np.abs(zmp - ref)[330:].max() < 0.005
    assert com[299, 0] > 0.02, "the CoM must move before the ZMP reference does"
    assert com[-1, 0] == pytest.approx(0.1, abs=1e-3)


def test_preview_zmp_tracks_the_gait_after_the_start_transient():
    gait, pc = make_gait(double_support=0.04), PreviewController(HEIGHT)
    times = np.arange(0, gait.end, pc.dt)
    ref = np.array([gait.zmp(t) for t in times])
    *_, zmp = pc.generate(ref)
    assert np.abs(zmp - ref)[30:].max() < 0.03


def test_gait_schedule():
    gait = make_gait()
    kinds = [p.kind for p in gait.phases]
    assert kinds.count("single") == len(gait.contacts) - 2
    for a, b in zip(gait.phases, gait.phases[1:], strict=False):
        assert a.end == b.start
        if a.kind == "double":
            assert dict(a.b).keys() <= {i for i, _ in (*a.a, *a.b)}
    for t in np.linspace(0, gait.end + 1, 200):
        assert sum(gait.weights(t).values()) == pytest.approx(1.0)
    end = gait.end
    gait.shift(1, -0.1)
    assert gait.end == pytest.approx(end - 0.1)
    n = len(gait.contacts)
    gait.extend([Footstep(gait.contacts[-2].side, 0.8, 0.0)])
    assert len(gait.contacts) == n + 1 and gait.phases[-1].end == np.inf


def test_gait_rejects_hopping():
    with pytest.raises(ValueError):
        Gait(FEET, [Footstep("left", 0.1, 0.1), Footstep("left", 0.2, 0.1)], GaitTiming())


def _mpc_solution(cfg, vel=(0.0, 0.0), obstacles=None):
    gait = make_gait()
    mpc = WalkingMPC(HEIGHT, cfg, obstacles)
    t = gait.phases[1].start + 0.1  # early in the first single support, left foot swinging
    pc = PreviewController(HEIGHT)
    times = np.arange(0, gait.end + 2, pc.dt)
    c, v, _, _ = pc.generate(np.array([gait.zmp(s) for s in times]))

    def ref(s):
        i = np.clip((np.asarray(s) / pc.dt).astype(int), 0, len(times) - 1)
        return c[i], v[i]

    com, cv = ref([t])
    plan = [x.xy for x in gait.contacts]
    sol = mpc.solve(t, com[0], cv[0] + vel, [0, 0], gait, ref, plan)
    return gait, sol, plan


def test_mpc_keeps_zmp_on_the_stance_foot():
    gait, sol, plan = _mpc_solution(MPCConfig())
    assert sol.ok
    stance = gait.contacts[1]
    assert abs(sol.zmp[0, 0] - stance.x) <= 0.085 and abs(sol.zmp[0, 1] - stance.y) <= 0.025
    assert np.linalg.norm(sol.steps[2] - plan[2]) < 0.05


def test_mpc_steps_in_the_direction_of_a_push():
    _, calm, _ = _mpc_solution(MPCConfig())
    _, fwd, _ = _mpc_solution(MPCConfig(), vel=(0.3, 0.0))
    _, left, _ = _mpc_solution(MPCConfig(), vel=(0.0, 0.2))
    assert fwd.steps[2][0] > calm.steps[2][0] + 0.03
    assert left.steps[2][1] > calm.steps[2][1] + 0.03


def test_an_obstacle_that_is_not_in_the_way_changes_nothing():
    """The step that is best for balance is free here, so it has to be taken as it is."""
    push = (0.0, 0.2)
    _, clear, plan = _mpc_solution(MPCConfig(), vel=push)
    beside = Obstacle(plan[2][0] + 0.182, plan[2][1] + 0.105, 0.06)
    _, sol, _ = _mpc_solution(MPCConfig(), vel=push, obstacles=[beside])
    assert np.allclose(sol.steps[2], clear.steps[2], atol=1e-6)


def test_mpc_recovery_step_avoids_obstacle():
    ob = Obstacle(0.42, 0.11, 0.08, 0.1)
    _, free, _ = _mpc_solution(MPCConfig(), vel=(0.4, 0.0))
    _, sol, _ = _mpc_solution(MPCConfig(), vel=(0.4, 0.0), obstacles=[ob])
    assert sol.ok
    assert free.steps[2][0] > ob.x - ob.radius - 0.085  # would have hit it
    assert sol.steps[2][0] < ob.x - ob.radius - 0.085


def test_timing_steps_sooner_when_pushed():
    args = dict(u0=np.array([0.0, -0.11]), yaw=0.0, b_nom=np.array([0.05, -0.03]),
                f_nom=np.array([0.2, 0.11]), swing_xy=np.array([0.0, 0.11]), elapsed=0.1,
                remaining=0.32, omega=3.84, reach=((-0.3, 0.4), (0.17, 0.46)),
                swing_speed=2.4, cfg=TimingConfig())
    # nominal DCM at touchdown = f + b
    xi = args["u0"] + (args["f_nom"] + args["b_nom"] - args["u0"]) * np.exp(-3.84 * 0.32)
    assert best_remaining_time(xi, **args) == pytest.approx(0.32, abs=0.02)
    assert best_remaining_time(xi + [0.0, 0.15], **args) < 0.25


def test_swing_lands_on_a_moving_target():
    foot = SwingFoot([0, 0], 0.0, 0.0, 0.4, 0.06)
    top = 0.0
    for k in range(200):
        target = [0.2, 0.0] if k < 100 else [0.3, 0.05]
        p, yaw, v, a = foot.advance(0.002, target, 0.1)
        top = max(top, p[2])
    assert np.allclose(p, [0.3, 0.05, 0.0], atol=2e-3)
    assert yaw == pytest.approx(0.1, abs=1e-6) and 0.055 < top < 0.075


def test_geometry():
    hull = convex_hull([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5], [0.5, 0.0]])
    assert len(hull) == 4
    A, b = halfplanes(hull)
    assert np.all(A @ [0.5, 0.5] < b)
    assert polygon_margin(np.array([0.5, 0.9]), hull) == pytest.approx(0.1)
    assert polygon_margin(np.array([1.2, 0.5]), hull) == pytest.approx(-0.2)
    for angle in (0.0, 1e-8, 1.0, -2.5, np.pi):
        assert abs(rot_log(rotz(angle))[2]) == pytest.approx(abs(angle), abs=1e-6)
