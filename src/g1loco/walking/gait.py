"""Footstep sequence -> timed contact schedule and reference ZMP."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..geometry import wrap
from ..model import SIGN


@dataclass
class Footstep:
    side: str
    x: float
    y: float
    yaw: float = 0.0
    z: float = 0.0  # height of the ground there
    slope: tuple = (0.0, 0.0)  # and how it rises along world x and y (m per m)

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])


@dataclass
class GaitTiming:
    single_support: float = 0.38
    double_support: float = 0.02
    initial: float = 0.90  # weight shift onto the first stance foot
    final: float = 0.60  # weight shift back to the middle


@dataclass(frozen=True)
class Phase:
    kind: str  # "double" or "single"
    start: float
    end: float
    a: tuple  # ZMP weights over contacts at the start: ((contact, weight), ...)
    b: tuple  # and at the end
    swing: int | None = None  # contact index the swing foot is heading to

    def blend(self, t: float) -> float:
        return float(np.clip((t - self.start) / (self.end - self.start), 0.0, 1.0))


class Gait:
    """Contacts are numbered in landing order: C0, C1 are the initial feet.

    Step ``i`` (i >= 2) moves the foot from C[i-2] to C[i] while C[i-1] is the stance foot.
    """

    def __init__(self, initial: dict[str, Footstep], steps: list[Footstep], timing: GaitTiming,
                 t0: float = 0.0):
        first = steps[0].side if steps else "left"
        other = "right" if first == "left" else "left"
        self.contacts = [initial[first], initial[other], *steps]
        for i in range(2, len(self.contacts)):
            if self.contacts[i].side == self.contacts[i - 1].side:
                raise ValueError("footsteps must alternate between feet")
        self.timing = timing
        self.phases: list[Phase] = []
        if steps:
            mid = ((0, 0.5), (1, 0.5))
            self.phases.append(Phase("double", t0, t0 + timing.initial, mid, ((1, 1.0),)))
            t0 += timing.initial
        self._schedule(2, t0)

    def _schedule(self, first: int, t: float) -> None:
        timing, n = self.timing, len(self.contacts)
        for i in range(first, n):
            stance = ((i - 1, 1.0),)
            self.phases.append(Phase("single", t, t + timing.single_support, stance, stance, i))
            t += timing.single_support
            if i < n - 1:
                b, dur = ((i, 1.0),), timing.double_support
            else:
                b, dur = ((i - 1, 0.5), (i, 0.5)), timing.final
            self.phases.append(Phase("double", t, t + dur, stance, b))
            t += dur
        self.end = t
        last = ((n - 2, 0.5), (n - 1, 0.5))
        self.phases.append(Phase("double", t, np.inf, last, last))

    def extend(self, steps: list[Footstep]) -> None:
        """Append steps while the current last step is still ahead or has just landed."""
        n = len(self.contacts)
        self.contacts += steps
        del self.phases[-2:]  # final weight shift and standing
        t = self.phases[-1].end
        dur = self.timing.double_support
        self.phases.append(Phase("double", t, t + dur, ((n - 2, 1.0),), ((n - 1, 1.0),)))
        self._schedule(n, t + dur)

    def truncate(self, last: int) -> None:
        """Forget every step after contact ``last``, which is in the air or on the ground."""
        k = next(k for k, ph in enumerate(self.phases) if ph.swing == last)
        del self.phases[k + 1 :], self.contacts[last + 1 :]
        t, stance = self.phases[-1].end, ((last - 1, 1.0),)
        both = ((last - 1, 0.5), (last, 0.5))
        self.end = t + self.timing.final
        self.phases.append(Phase("double", t, self.end, stance, both))
        self.phases.append(Phase("double", self.end, np.inf, both, both))

    def shift(self, k: int, delta: float) -> None:
        """Lengthen phase k by delta seconds, moving everything after it."""
        self.phases[k] = replace(self.phases[k], end=self.phases[k].end + delta)
        for j in range(k + 1, len(self.phases)):
            ph = self.phases[j]
            self.phases[j] = replace(ph, start=ph.start + delta, end=ph.end + delta)
        self.end += delta

    def index(self, t: float) -> int:
        for k, ph in enumerate(self.phases):
            if t < ph.end:
                return k
        return len(self.phases) - 1

    def phase(self, t: float) -> Phase:
        return self.phases[self.index(t)]

    def weights(self, t: float, phase: Phase | None = None) -> dict[int, float]:
        """Contact weights whose convex combination is the reference ZMP."""
        ph = phase or self.phase(t)
        s = 0.0 if np.isinf(ph.end) else ph.blend(t)
        out: dict[int, float] = {}
        for pairs, scale in ((ph.a, 1.0 - s), (ph.b, s)):
            for i, w in pairs:
                out[i] = out.get(i, 0.0) + w * scale
        return {i: w for i, w in out.items() if w > 1e-9}

    def zmp(self, t: float, inset: float = 0.0) -> np.ndarray:
        """Reference ZMP; ``inset`` pulls it from the sole centre toward the body midline."""
        out = np.zeros(2)
        for i, w in self.weights(t).items():
            out += w * self.contact_zmp(i, inset)
        return out

    def contact_zmp(self, i: int, inset: float = 0.0) -> np.ndarray:
        c = self.contacts[i]
        return c.xy + inset * SIGN[c.side] * np.array([np.sin(c.yaw), -np.cos(c.yaw)])

    def feet(self, t: float) -> dict[str, int]:
        """Latest contact index of each foot at time t (the swing foot's is its target)."""
        latest = 1
        for ph in self.phases[: self.index(t) + 1]:
            if ph.swing is not None:
                latest = ph.swing
        return {self.contacts[i].side: i for i in (latest - 1, latest)}

    def ground(self, t: float) -> tuple[float, float, float]:
        """Mean height of the feet, eased across each swing, with its two derivatives."""
        ph = self.phase(t)
        z = [self.contacts[i].z for i in sorted(self.feet(t).values())]
        now = (z[0] + z[1]) / 2
        if ph.swing is None:
            return now, 0.0, 0.0
        T, s = ph.end - ph.start, ph.blend(t)
        d = now - (self.contacts[ph.swing - 2].z + z[0]) / 2
        return (now - d + d * (10 * s**3 - 15 * s**4 + 6 * s**5),
                d * (30 * s**2 - 60 * s**3 + 30 * s**4) / T,
                d * (60 * s - 180 * s**2 + 120 * s**3) / T**2)

    def heading(self, t: float) -> float:
        """Body yaw reference: average foot yaw, eased across each swing."""
        k = self.index(t)
        ph = self.phases[k]
        f = sorted(self.feet(t).values())
        yaw = [self.contacts[i].yaw for i in f]
        now = yaw[0] + 0.5 * wrap(yaw[1] - yaw[0])
        if ph.swing is None:
            return now
        prev = self.contacts[ph.swing - 2].yaw
        before = yaw[0] + 0.5 * wrap(prev - yaw[0])
        s = ph.blend(t)
        return before + (3 * s**2 - 2 * s**3) * wrap(now - before)


def straight_steps(distance: float, step: float = 0.22, width: float = 0.22) -> list[Footstep]:
    """Straight-line walk from the origin, ending with the feet together."""
    n = max(1, int(np.ceil(distance / step - 1e-9)))
    xs = np.linspace(0, distance, n + 1)[1:]
    sides = ("left", "right")
    steps = [Footstep(sides[i % 2], x, SIGN[sides[i % 2]] * width / 2) for i, x in enumerate(xs)]
    last = sides[n % 2]
    return [*steps, Footstep(last, distance, SIGN[last] * width / 2)]
