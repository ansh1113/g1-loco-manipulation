"""Feeling whether the ground gives way, and what that means for the use of the sole.

While weight moves onto a new foot, soft ground lets it sink in proportion to the load. Seen
against the other foot this needs only the joint angles, so drift of the state estimate does not
matter, and steady sensor offsets cancel. The other foot rises at the same time, so the result is
the sum of both.

A foot on a bed of springs stays in full contact only while the centre of pressure is inside the
middle third of the sole. Pushing nearer to an edge, as on hard ground, rolls the foot over it.
The rest of the balance has to come from where the next foot lands, see ``WalkingMPC``.
"""

from __future__ import annotations

import numpy as np

GIVE = 6.0, 14.0  # mm per kN of both feet together: felt on hard ground at most, and surely soft
MOST_GIVE = 70.0
SHARE = 0.5, 1 / 3  # of the sole length and width that soft ground carries well


class SoftnessSense:
    max_tilt = 0.07  # rad, more than sensor errors explain
    settling = 0.03  # s after touchdown in which the foot may still be coming down
    dip = 40.0  # N, a drop in load that is more than noise
    min_samples, min_load = 10, 60.0  # ticks and newtons needed before a step says anything

    def __init__(self) -> None:
        self.give = 0.0  # what the ground did lately (mm per kN)
        self._before, self._read = 0.0, True
        self.start()

    def start(self, new: bool = False) -> None:
        """A foot has just landed, maybe on a ``new`` surface: careful until that proves firm."""
        if not self._read:
            self.give *= 0.5  # an old impression fades if nothing confirms it
        self._new, self._planted, self._read = new, None, False
        self.careful = new
        self._before = self.give
        self._restart()

    def _restart(self) -> None:
        self._sums, self._range = np.zeros(5), [np.inf, -np.inf]

    def feel(self, time: float, sink: float, load: float) -> None:
        """``time`` since touchdown (s), ``sink``: height of the other foot above this one (m),
        ``load``: force on this one (N)."""
        if time < self.settling:
            return
        if load < self._range[1] - self.dip:
            self._restart()  # that was only the impact of the landing
        if load < self._range[1]:
            return  # only while the load grows: a foot that lifts off again rises on any ground
        x, y = 1e-3 * load, 1e3 * sink
        self._sums += 1.0, x, y, x * x, x * y
        self._range = [min(self._range[0], load), max(self._range[1], load)]
        n, sx, sy, sxx, sxy = self._sums
        if n < self.min_samples or self._range[1] - self._range[0] < self.min_load:
            return
        slope = (n * sxy - sx * sy) / max(n * sxx - sx * sx, 1e-9)
        # One step can mislead, two rarely do.
        slope, self.careful = float(np.clip(slope, 0.0, MOST_GIVE)), False
        self.give, self._read = slope if self._new else 0.5 * (self._before + slope), True

    def tilts(self, up, surface) -> None:
        """Normals of the sole that carries the weight, and of the mapped surface under it. On
        hard ground the foot could not turn, so do not wait for the next step to be sure.
        The map can be wrong about a slope, so the foot must also have turned since it landed.
        """
        if self._planted is None:
            self._planted = up
        turned = min(np.linalg.norm(up - surface), np.linalg.norm(up - self._planted))
        if turned > self.max_tilt:
            self.give = max(self.give, GIVE[1])

    @property
    def soft(self) -> float:
        """From 0 on hard ground to 1 on soft ground."""
        return float(np.interp(self.give, GIVE, (0.0, 1.0)))

    def sink(self, load: float, last: bool = True) -> float:
        """How deep (m) the ``last`` foot, or the one before it, stands in the ground.

        What is felt is twice that: as the weight moves over, one foot sinks and the other
        comes up."""
        give = self.give if last else self._before
        return 0.5e-6 * give * float(np.interp(give, GIVE, (0.0, 1.0))) * max(load, 0.0)

    @property
    def share(self) -> tuple[float, float]:
        """Share of the sole length and width to use."""
        soft = 1.0 if self.careful else self.soft
        return 1.0 - soft * (1.0 - SHARE[0]), 1.0 - soft * (1.0 - SHARE[1])
