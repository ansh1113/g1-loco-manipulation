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
    settling = 0.05  # s after touchdown in which the foot may still be coming down
    fading = 0.5  # of an impression that was never measured, per step
    smoothing = 0.2  # share of the newest reading in the running averages, against chatter
    min_samples = 5
    doubt = 1e-3  # kN^2: (1 mm of wobble / 30 mm per kN between hard and soft ground) squared
    doubt_when_new = 3e-4  # less on a new surface, about which earlier steps say little
    rolling_back = 0.03  # kN back off the new foot, after which its loading starts afresh

    def __init__(self) -> None:
        self.give = 0.0  # what the ground did lately (mm per kN)
        self._before, self._measured, self._new_steps = 0.0, True, 0
        self.start()

    def start(self, new: bool = False) -> None:
        """A foot has just landed, maybe on a ``new`` surface: careful until that proves firm."""
        if not self._measured:
            self.give *= self.fading
        self.careful, self._planted = new, None
        self._new_steps = 2 if new else max(0, self._new_steps - 1)  # until both feet are on it
        self._before, self._mean, self._time = self.give, None, 0.0
        self._sums, self._top = np.zeros(5), -np.inf

    def feel(self, time: float, sink: float, load: float, other: float) -> None:
        """``time`` since touchdown (s), ``sink``: height of the other foot above this one (m),
        ``load`` and ``other``: force on this foot and on the other one (N)."""
        if time < self._time:
            return  # both feet have been standing for longer than one step
        self._time = time
        # Both averaged alike: a lag in only one of them would look like more or less give.
        now = np.array([sink, 0.5 * (load - other)])
        self._mean = now if self._mean is None else (
            self._mean + self.smoothing * (now - self._mean))
        if time < self.settling:
            return
        # Only weight moving onto the new foot tells something. The bump of the touchdown can
        # roll it back while the foot settles, which would look just like soft ground.
        x, y = 1e-3 * self._mean[1], 1e3 * self._mean[0]
        if x < self._top - self.rolling_back:
            self._sums, self._top = np.zeros(5), x
        elif x < self._top:
            return
        self._top = max(self._top, x)
        self._sums += 1.0, x, y, x * x, x * y
        n, sx, sy, sxx, sxy = self._sums
        if n < self.min_samples:
            return
        # Weigh the slope of this step against the earlier impression: the more weight has
        # moved, the less a wobble of the foot can matter.
        shift, both = sxx / n - (sx / n) ** 2, sxy / n - sx * sy / n**2
        doubt = self.doubt_when_new if self._new_steps else self.doubt
        give = (both + doubt * self._before) / (shift + doubt)
        self.give = float(np.clip(give, 0.0, MOST_GIVE))
        if shift > doubt:
            self.careful, self._measured = False, True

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
            # A stretched leg can also tip the foot, so this alone is a guess. Together with
            # ground that already felt a bit soft, it is not.
            self._measured &= self.give > GIVE[0]
            self.give = GIVE[1]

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
