"""Feeling whether the ground gives way, and what that means for the use of the sole.

While weight moves from one foot to the other, soft ground lets the first rise and the second sink
in proportion. The height between the feet needs only the joint angles, so drift of the state
estimate does not matter, and steady sensor offsets cancel. What is felt is the sum of both feet.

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
    fading = 0.5, 0.9  # per step without a reading: of a guess, and of something measured
    smoothing = 0.2  # share of the newest reading in the running averages, against chatter
    min_samples, min_shift = 10, 0.06  # ticks and kN needed before a step says anything
    implausible = 120.0  # mm per kN, more than ground that can be walked on gives

    def __init__(self) -> None:
        self.give = 0.0  # what the ground did lately (mm per kN)
        self._before, self._read, self._measured = 0.0, True, False
        self.start()

    def start(self, new: bool = False) -> None:
        """A foot has just landed, maybe on a ``new`` surface: careful until that proves firm."""
        if not self._read:
            self.give *= self.fading[self._measured]
        self._new, self._planted, self._read = new, None, False
        self.careful = new
        self._before, self._mean = self.give, None
        self._sums, self._range = np.zeros(5), [np.inf, -np.inf]

    def feel(self, time: float, sink: float, load: float, other: float) -> None:
        """``time`` since touchdown (s), ``sink``: height of the other foot above this one (m),
        ``load`` and ``other``: force on this foot and on the other one (N)."""
        # Both averaged alike: a lag in only one of them would look like more or less give.
        now = np.array([sink, 0.5 * (load - other)])
        self._mean = now if self._mean is None else (
            self._mean + self.smoothing * (now - self._mean))
        if time < self.settling:
            return
        x, y = 1e-3 * self._mean[1], 1e3 * self._mean[0]
        self._sums += 1.0, x, y, x * x, x * y
        self._range = [min(self._range[0], x), max(self._range[1], x)]
        n, sx, sy, sxx, sxy = self._sums
        if n < self.min_samples or self._range[1] - self._range[0] < self.min_shift:
            return
        slope = (n * sxy - sx * sy) / max(n * sxx - sx * sx, 1e-9)
        if slope > self.implausible:
            return  # a foot that moves by itself, not one that sinks
        # A foot that still moves can make hard ground feel soft, so that takes two steps to
        # believe. Soft ground never feels firm.
        slope, self.careful = float(np.clip(slope, 0.0, MOST_GIVE)), False
        sure = self._new or slope < GIVE[0]
        self.give, self._read = slope if sure else 0.5 * (self._before + slope), True
        self._measured = True

    def tilts(self, up, surface) -> None:
        """Normals of the sole that carries the weight, and of the mapped surface under it. On
        hard ground the foot could not turn, so do not wait for the next step to be sure.
        The map can be wrong about a slope, so the foot must also have turned since it landed.
        """
        if self._planted is None:
            self._planted = up
        self.careful = False  # it carries the robot, and from here on tilting would show
        turned = min(np.linalg.norm(up - surface), np.linalg.norm(up - self._planted))
        if turned > self.max_tilt and self.give < GIVE[1]:
            self.give, self._measured = GIVE[1], False  # a stretched leg can also tip the foot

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
