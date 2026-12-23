"""Step-timing adaptation from the divergent component of motion (DCM).

While standing on one foot at ``u0`` the DCM ``xi = c + v / omega`` escapes as

    xi(T) = u0 + (xi - u0) exp(omega T),

so after a push the most effective correction is often to step *sooner*. At touchdown the
DCM should sit at the nominal offset ``b`` from the new foothold ``F``. For a grid of
remaining times T this module finds the best reachable F and scores what is left over
(compare the QP of Khadiv et al., T-RO 2020, which linearises the same relation).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry import rot2


@dataclass
class TimingConfig:
    min_single_support: float = 0.20
    max_extension: float = 0.0
    min_remaining: float = 0.08
    w_offset: float = 100.0  # DCM error that no foothold can absorb
    w_step: float = 1.0
    w_time: float = 5.6
    zmp_authority: tuple = (0.06, 0.015)  # ankle strategy, in the foot frame (m)
    deadband: float = 0.01


def best_remaining_time(xi, u0, yaw, b_nom, f_nom, swing_xy, elapsed, remaining, omega,
                        reach, swing_speed, cfg: TimingConfig, share=(1.0, 1.0)) -> float:
    """Remaining single-support time. ``reach`` = ((xmin, xmax), (ymin, ymax)) from u0, ``share``
    of the sole that the ground lets the ankles use."""
    lo = max(cfg.min_remaining, cfg.min_single_support - elapsed)
    hi = remaining + cfg.max_extension
    if remaining <= cfg.min_remaining or lo >= hi:
        return remaining
    T = np.append(np.linspace(lo, hi, 25), np.clip(remaining, lo, hi))
    R = rot2(yaw)
    grow = np.exp(omega * T)[:, None]
    landing = ((xi - u0) @ R) * grow - b_nom @ R  # foothold that would be ideal, stance frame
    nominal, swing = (f_nom - u0) @ R, (swing_xy - u0) @ R
    budget = swing_speed * np.maximum(T - 0.06, 0.0)[:, None]
    low = np.maximum(np.array([r[0] for r in reach]), swing - budget)
    high = np.minimum(np.array([r[1] for r in reach]), swing + budget)
    ankle = np.array(cfg.zmp_authority) * share * (grow - 1.0)
    # The ankles absorb what they can, the foothold takes the rest, within reach.
    error = landing - nominal
    wanted = nominal + np.sign(error) * np.maximum(np.abs(error) - ankle, 0.0)
    foot = np.minimum(np.maximum(wanted, low), np.maximum(high, low))
    left = np.maximum(np.abs(wanted - foot), 0.0)
    cost = (cfg.w_offset * (left**2).sum(1) + cfg.w_step * ((foot - nominal) ** 2).sum(1)
            + cfg.w_time * (T - remaining) ** 2)
    k = int(np.argmin(cost))
    return float(T[k]) if cost[-1] - cost[k] > 1e-4 else remaining
