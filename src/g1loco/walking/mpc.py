"""Walking MPC on the linear inverted pendulum, with footstep adjustment.

Variables are the piecewise-constant ZMP over the horizon and the landing positions of the
steps that start or end inside it. The support constraint of a future step is expressed
relative to that step's *variable* position, so the optimiser trades ZMP motion against
moving the next foothold (Herdt et al. 2010, Diedam et al. 2008).

    min  sum |c - c_ref(F)|^2 + |v - v_ref|^2 + |p - p_foot(F)|^2 + |dp|^2
         + |xi_N - xi_ref(F)|^2 + |dF - dF_plan|^2
    s.t. p_k in support polygon(F),  F in reachable region,  F clear of obstacles
"""

from __future__ import annotations

from dataclasses import dataclass

import daqp
import numpy as np

from ..geometry import convex_hull, halfplanes, rect, rot2
from ..model import FOOT_HALF_LENGTH, FOOT_HALF_WIDTH, SIGN, Obstacle
from .gait import Gait
from .preview import GRAVITY

INF = 1e30
SOFT = 8


@dataclass
class MPCConfig:
    dt: float = 0.05
    n: int = 28
    adjust_steps: bool = True
    max_steps: int = 3  # footholds treated as variables
    w_pos: float = 4.3
    w_vel: float = 0.15
    w_zmp: float = 1.8
    w_dzmp: float = 0.05
    w_dzmp_now: float = 0.0  # continuity with the ZMP applied in the previous solve
    w_terminal: float = 620.0
    w_step: float = 4.4  # deviation from the planned stride
    w_step_abs: float = 1.7  # deviation from the planned foothold
    # Soft ground carries only small corrections by the ankles, so there the steps must do more:
    soft_plan: float = 0.3  # factor on w_step and w_step_abs
    soft_w_dcm: float = 100.0  # DCM error at every instant, or it is left to later steps forever
    zmp_margin: float = 0.006  # shrink of the sole used for planning
    zmp_inset: float = 0.0
    # reachable landing region in the stance foot frame
    step_back: float = 0.30
    step_forward: float = 0.40
    step_in: float = 0.11
    step_out: float = 0.60
    swing_speed: float = 3.0  # retargeting budget for the foot in flight (m/s)
    obstacle_margin: float = 0.03
    ways: int = 6  # ways around a blocked foothold to compare
    w_violation: float = 1e4  # price of missing a soft limit when comparing them (1/m^2)
    w_switch: float = 5.0  # price of moving the foothold away from its present target (1/m^2)


@dataclass
class MPCResult:
    zmp: np.ndarray  # (N, 2)
    com: np.ndarray  # (N, 2) predicted positions at the end of each interval
    steps: dict  # contact index -> xy
    ok: bool


class WalkingMPC:
    def __init__(self, height: float, config: MPCConfig | None = None,
                 obstacles: list[Obstacle] | None = None):
        self.cfg = cfg = config or MPCConfig()
        self.obstacles = obstacles or []
        self.share = 1.0, 1.0  # of the sole, that the ground lets us use
        self.soft = 0.0  # how soft the ground is, from 0 to 1, see walking.softness
        self.omega = w = np.sqrt(GRAVITY / height)
        ch, sh = np.cosh(w * cfg.dt), np.sinh(w * cfg.dt)
        A = np.array([[ch, sh / w], [w * sh, ch]])
        B = np.array([1 - ch, -w * sh])
        n = cfg.n
        self.Phi = np.zeros((n, 2, 2))  # state after k+1 intervals from the initial state
        self.Gam = np.zeros((n, 2, n))  # ... and from the ZMP sequence
        Ak = np.eye(2)
        for k in range(n):
            if k:
                self.Gam[k] = A @ self.Gam[k - 1]
            self.Gam[k][:, k] = B
            Ak = A @ Ak
            self.Phi[k] = Ak
        self.D = np.eye(n) - np.eye(n, k=-1)
        self.failures = 0

    def solve(self, t: float, com, vel, zmp_prev, gait: Gait, ref, plan_steps: list,
              swing_xy=None, world_plan=None, regions=None) -> MPCResult:
        """``ref(times) -> (pos, vel)``; ``plan_steps[i]`` is the nominal xy of contact i.

        ``regions(i, xy)`` returns nothing if contact i can land at ``xy``, and otherwise a
        choice of places where it can, each a list of (normal, low, high).
        """
        cfg, n, w = self.cfg, self.cfg.n, self.omega
        mids = t + (np.arange(n) + 0.5) * cfg.dt
        mids[0] = t + 0.005  # the first ZMP is applied right away
        phases = [gait.phase(s) for s in mids]
        current = gait.phase(t)
        landed_max = max(gait.feet(t).values())
        if current.swing is not None:
            landed_max = current.swing - 1

        variable: list[int] = []
        if cfg.adjust_steps:
            last = max(i for ph in phases for i, _ in (*ph.a, *ph.b))
            variable = list(range(landed_max + 1, min(last, landed_max + cfg.max_steps) + 1))
        m = len(variable)
        col = {c: n + j for j, c in enumerate(variable)}
        nz = n + m  # per axis; full vector is [axis x, axis y]

        # Reference ZMP = Wv * F + fixed part.
        Wv, fixed = np.zeros((n, m)), np.zeros((n, 2))
        weights = [gait.weights(s, ph) for s, ph in zip(mids, phases, strict=True)]
        for k, ws in enumerate(weights):
            for i, a in ws.items():
                if i in col:
                    Wv[k, col[i] - n] += a
                    fixed[k] += a * (gait.contact_zmp(i, cfg.zmp_inset) - gait.contacts[i].xy)
                else:
                    fixed[k] += a * gait.contact_zmp(i, cfg.zmp_inset)

        c_ref, v_ref = ref(t + (np.arange(n) + 1) * cfg.dt)
        x0 = np.array([com, vel])  # (2 states, 2 axes)
        free = self.Phi @ x0  # (n, 2, 2)
        Gp, Gv = self.Gam[:, 0], self.Gam[:, 1]
        Gt = Gp[-1] + Gv[-1] / w
        rt = (c_ref[-1] + v_ref[-1] / w) - (free[-1, 0] + free[-1, 1] / w)

        # When footholds move, the CoM reference moves along with the feet carrying it.
        plan = np.array([plan_steps[i] for i in variable]).reshape(m, 2)
        shift = Wv @ plan
        P = np.hstack([Gp, -Wv])
        Tn = np.concatenate([Gt, -Wv[-1]])

        H1 = cfg.w_pos * P.T @ P + cfg.w_terminal * np.outer(Tn, Tn)
        H1[:n, :n] += cfg.w_vel * Gv.T @ Gv + cfg.w_dzmp * self.D[1:].T @ self.D[1:]
        H1[0, 0] += cfg.w_dzmp_now
        if self.soft > 0.0:
            along = self.soft * cfg.soft_w_dcm * np.hstack([Gp + Gv / w, -Wv]).T
            H1 += along @ np.hstack([Gp + Gv / w, -Wv])
        g1 = -(cfg.w_pos * P.T @ (c_ref - shift - free[:, 0])
               + cfg.w_terminal * np.outer(Tn, rt - shift[-1]))
        g1[:n] -= cfg.w_vel * Gv.T @ (v_ref - free[:, 1])
        g1[0] -= cfg.w_dzmp_now * np.asarray(zmp_prev)
        if self.soft > 0.0:
            g1 -= along @ (c_ref + v_ref / w - shift - free[:, 0] - free[:, 1] / w)
        E = np.hstack([np.eye(n), -Wv])
        H1 += cfg.w_zmp * E.T @ E
        g1 -= cfg.w_zmp * E.T @ fixed
        pull = 1.0 - self.soft * (1.0 - cfg.soft_plan)
        w_abs, w_step = pull * cfg.w_step_abs, pull * cfg.w_step
        for i, j in col.items():
            H1[j, j] += w_abs
            g1[j] -= w_abs * plan_steps[i]
            # keep the planned displacement from the previous foothold
            e = np.zeros(nz)
            e[j] = 1.0
            rel = np.array(plan_steps[i], dtype=float)
            if i - 1 in col:
                e[col[i - 1]] = -1.0
                rel = rel - plan_steps[i - 1]
            H1 += w_step * np.outer(e, e)
            g1 -= w_step * np.outer(e, rel)

        H = np.zeros((2 * nz, 2 * nz))
        H[:nz, :nz] = H[nz:, nz:] = H1
        g = g1.T.ravel()

        rows, lo, hi, sense = [], [], [], []

        def add(row, low, high, flag=0):
            rows.append(row)
            lo.append(low)
            hi.append(high)
            sense.append(flag)

        hx = self.share[0] * (FOOT_HALF_LENGTH - cfg.zmp_margin)
        hy = self.share[1] * (FOOT_HALF_WIDTH - cfg.zmp_margin)
        cache: dict = {}
        latest = np.array([gait.contacts[i].xy for i in variable]).reshape(m, 2)
        for k, (ph, ws) in enumerate(zip(phases, weights, strict=True)):
            ids = sorted({i for i, _ in (*ph.a, *ph.b)})
            if len(ids) == 2:
                # Hull of both feet at their latest positions; if a foothold is still
                # variable the polygon translates with it (weighted like the ZMP).
                key = tuple(ids)
                if key not in cache:
                    pts = [rect(gait.contacts[i].xy, gait.contacts[i].yaw, hx, hy) for i in ids]
                    cache[key] = halfplanes(convex_hull(np.vstack(pts)))
                moved = Wv[k] @ latest
                for a, b in zip(*cache[key], strict=True):
                    row = np.zeros(2 * nz)
                    row[k], row[nz + k] = a
                    row[n : n + m], row[nz + n : nz + n + m] = -a[0] * Wv[k], -a[1] * Wv[k]
                    add(row, -INF, b - a @ moved)
                continue
            # Single support: the sole itself, possibly at a variable foothold.
            yaw = gait.contacts[ids[-1]].yaw
            half = (hx, hy)
            centre = np.zeros(2)
            for i, a in ws.items():
                if i not in col:
                    centre += a * gait.contacts[i].xy
            for axis, h in zip(rot2(yaw).T, half, strict=True):
                row = np.zeros(2 * nz)
                row[k], row[nz + k] = axis
                row[n : n + m] = -axis[0] * Wv[k]
                row[nz + n : nz + n + m] = -axis[1] * Wv[k]
                c = axis @ centre
                add(row, c - h, c + h)

        for i, j in col.items():
            stance = gait.contacts[i - 1]
            R = rot2(stance.yaw)
            limits = self.reach(gait.contacts[i].side)
            for axis, (low, high) in zip(R.T, limits, strict=True):
                row = np.zeros(2 * nz)
                row[j], row[nz + j] = axis
                off = 0.0
                if i - 1 in col:
                    row[col[i - 1]], row[nz + col[i - 1]] = -axis
                else:
                    off = axis @ stance.xy
                add(row, low + off, high + off, SOFT)
            if i == current.swing and swing_xy is not None:
                budget = cfg.swing_speed * max(current.end - t - 0.08, 0.0)
                for ax in range(2):
                    row = np.zeros(2 * nz)
                    row[ax * nz + j] = 1.0
                    here = gait.contacts[i].xy[ax]
                    # never exclude the current target
                    add(row, min(swing_xy[ax] - budget, here), max(swing_xy[ax] + budget, here))

        fixed_rows = np.array(rows), np.array(lo), np.array(hi), np.array(sense)

        def optimise(extra: list[tuple]):
            """Solve with extra rows (contact, normal, low, high) on the footholds."""
            A = np.zeros((len(extra), 2 * nz))
            for row, (i, normal, _, _) in zip(A, extra, strict=True):
                row[col[i]], row[nz + col[i]] = normal
            A = np.vstack([fixed_rows[0], A])
            low = np.r_[fixed_rows[1], [e[2] for e in extra]]
            high = np.r_[fixed_rows[2], [e[3] for e in extra]]
            soft = np.r_[fixed_rows[3], np.full(len(extra), SOFT)]
            x, _, flag, _ = daqp.solve(
                H, g, A, np.r_[np.full(2 * nz, INF), high], np.r_[np.full(2 * nz, -INF), low],
                np.r_[np.zeros(2 * nz), soft].astype(np.int32),
            )
            if flag <= 0 or not np.all(np.isfinite(x)):
                return None, INF
            excess = np.maximum(0.0, np.maximum(A @ x - high, low - A @ x))[soft > 0]
            return x, 0.5 * x @ H @ x + g @ x + cfg.w_violation * excess @ excess

        x, _ = optimise([])
        if x is not None and m:
            safe = plan_steps if world_plan is None else world_plan
            x = self._avoid(x, variable, col, nz, gait, safe, regions, optimise)
        if x is None:
            self.failures += 1
            return MPCResult(np.zeros((n, 2)), free[:, 0], {}, False)
        X = x.reshape(2, nz).T
        return MPCResult(X[:n], free[:, 0] + Gp @ X[:n], {i: X[j] for i, j in col.items()}, True)

    # ---------------------------------------------------------------- footholds
    def _avoid(self, x, variable, col, nz, gait, safe, regions, optimise):
        """Move footholds off obstacles and edges in the way that costs the least balance.

        The free ground is not convex, so no single linear constraint describes it. Fixing one
        in advance, around the planned foothold, can forbid the very step that keeps the robot
        up. Instead, take the best footholds for balance, and only where one is blocked compare
        the ways around, one QP each.
        """
        extra: list[tuple] = []
        settled = set()
        for _ in range(2 * len(variable)):
            blocked = None
            for i in variable:
                if i in settled:
                    continue
                xy = np.array([x[col[i]], x[nz + col[i]]])
                options = self._ways_around(gait.contacts[i], xy, safe[i])
                if regions is not None and not options:
                    options = regions(i, xy)
                if options:
                    blocked = i, options
                    break
            if blocked is None:
                break
            i, options = blocked
            best = None
            for rows in options.values():
                y, cost = optimise(extra + [(i, *r) for r in rows])
                if y is None:
                    continue
                move = np.array([y[col[i]], y[nz + col[i]]]) - gait.contacts[i].xy
                cost += self.cfg.w_switch * move @ move  # do not keep changing its mind
                if best is None or cost < best[0]:
                    best = cost, y, rows
            if best is None:
                break
            _, x, rows = best
            settled.add(i)
            extra += [(i, *r) for r in rows]
        return x

    def _ways_around(self, step, xy, nominal) -> dict:
        """Half-planes that would clear the obstacles under a foothold; empty if it is free."""
        half = np.array([FOOT_HALF_LENGTH, FOOT_HALF_WIDTH + 0.01])
        R = rot2(step.yaw)

        def gap(p, ob):
            local = np.abs(R.T @ (np.asarray(p) - ob_xy))
            return float(np.linalg.norm(np.maximum(local - half, 0.0))) - ob.radius

        out: dict = {}
        for k, ob in enumerate(self.obstacles):
            ob_xy = np.array([ob.x, ob.y])
            if np.linalg.norm(xy - ob_xy) > ob.radius + 0.25:
                continue
            margin = min(self.cfg.obstacle_margin, max(gap(nominal, ob), 0.0))
            if gap(xy, ob) >= margin - 1e-3:
                continue
            ways = []
            for a in range(12):
                local = np.array([np.cos(a * np.pi / 6), np.sin(a * np.pi / 6)])
                normal = R @ local
                if ob.blocks_body and normal @ (np.asarray(nominal) - ob_xy) <= 0.0:
                    continue  # stay on the planned side of anything the body cannot pass over
                low = normal @ ob_xy + ob.radius + margin + np.abs(local) @ half
                ways.append((low - normal @ xy, (k, a), [(normal, low, INF)]))
            ways.sort(key=lambda w: w[0])
            return {name: rows for _, name, rows in ways[: self.cfg.ways]}
        return out

    def reach(self, side: str):
        """Landing region ((xmin, xmax), (ymin, ymax)) in the stance foot frame."""
        c = self.cfg
        lateral = (c.step_in, c.step_out) if SIGN[side] > 0 else (-c.step_out, -c.step_in)
        return (-c.step_back, c.step_forward), lateral
