import mujoco
import numpy as np
import pytest

from g1loco.control.wbc import Task, WholeBodyController
from g1loco.model import SIDES, Robot, build_model


@pytest.fixture(scope="module")
def robot():
    return Robot(build_model())


def random_state(robot, seed=0):
    rng = np.random.default_rng(seed)
    q = robot.standing_qpos()
    q[7:] += 0.15 * rng.normal(size=robot.nu)
    quat = np.array([1, 0.1, -0.2, 0.3])
    q[3:7] = quat / np.linalg.norm(quat)
    return q, 0.5 * rng.normal(size=robot.nv)


def test_jacobians_and_bias_match_finite_differences(robot):
    q, v = random_state(robot)

    def velocities(eps):
        qe = q.copy()
        mujoco.mj_integratePos(robot.m, qe, v, eps)
        robot.update(qe, v)
        return [robot.sole("left"), robot.palm("right"), (robot.com, None, None, robot.com_vel)]

    eps = 1e-6
    plus, minus = velocities(eps), velocities(-eps)
    robot.update(q, v)
    now = [robot.sole("left"), robot.palm("right"),
           (robot.com, None, None, robot.com_vel, robot.com_bias)]
    for p, m, n in zip(plus, minus, now, strict=True):
        assert np.allclose((p[0] - m[0]) / (2 * eps), n[3][:3], atol=1e-6)
        assert np.allclose((p[3] - m[3]) / (2 * eps), n[4], atol=1e-6)


def test_wbc_torques_reproduce_planned_acceleration(robot):
    """tau from the QP plus its contact forces must satisfy the full equations of motion."""
    q = robot.standing_qpos()
    robot.update(q, np.zeros(robot.nv))
    wbc = WholeBodyController(robot)
    acc = np.array([0.3, -0.2, 0.1])
    res = wbc.solve(list(SIDES), [Task(robot.J_com, robot.com_bias, acc, np.full(3, 100.0))])
    assert res.ok
    total = sum(f.sum(0) for f in res.forces.values())
    assert np.allclose(total, robot.mass * (acc + [0, 0, 9.81]), rtol=0.02, atol=2.0)
    rhs = np.zeros(robot.nv)
    rhs[6:] = res.tau
    for side in SIDES:
        p, R, J, *_ = robot.frame(robot.foot[side])
        for local, f in zip(robot.contact_points, res.forces[side], strict=True):
            rhs += J[:3].T @ f + J[3:].T @ np.cross(R @ local, f)
    assert np.allclose(robot.M @ res.qdd + robot.h, rhs, atol=1e-5)


def test_wbc_respects_friction_and_torque_limits(robot):
    robot.update(robot.standing_qpos(), np.zeros(robot.nv))
    wbc = WholeBodyController(robot)
    push = np.array([30.0, 0.0, 0.0])  # impossible CoM acceleration
    res = wbc.solve(list(SIDES), [Task(robot.J_com, robot.com_bias, push, np.full(3, 100.0))])
    assert res.ok
    assert np.all(np.abs(res.tau) <= robot.tau_max + 1e-6)
    for f in res.forces.values():
        assert np.all(f[:, 2] >= -1e-6)
        assert np.all(np.hypot(f[:, 0], f[:, 1]) <= wbc.cfg.friction * f[:, 2] + 1e-5)
