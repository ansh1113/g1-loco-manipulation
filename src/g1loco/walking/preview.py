"""Kajita's ZMP preview control (ICRA 2003).

The cart-table model with CoM jerk as input,

    x+ = A x + B u,   p = C x = x - (z_c / g) xdd,

is augmented with the integral of the ZMP error and solved as an infinite-horizon LQR.
The optimal input uses *future* reference ZMPs:

    u = -G_i sum(e) - G_x x + sum_{j=1..N} G_d(j) p_ref(k + j)

which is why the CoM starts moving before the ZMP reference does.

Preview control has no constraints: when a gait starts abruptly it asks for a brief ZMP
spike far outside the feet. It therefore only supplies the *reference* here; the MPC and
the whole-body QP enforce what the feet can really do.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_discrete_are

GRAVITY = 9.81


class PreviewController:
    def __init__(self, height: float, dt: float = 0.01, horizon: float = 1.6,
                 q_error: float = 1.0, r_jerk: float = 1e-6):
        self.dt, self.height = dt, height
        self.n = int(round(horizon / dt))
        self.A = np.array([[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]])
        self.B = np.array([dt**3 / 6, dt**2 / 2, dt])
        self.C = np.array([1.0, 0.0, -height / GRAVITY])

        Bt = np.r_[self.C @ self.B, self.B][:, None]
        Ft = np.vstack([self.C @ self.A, self.A])
        At = np.column_stack([[1.0, 0, 0, 0], Ft])
        Q = np.zeros((4, 4))
        Q[0, 0] = q_error
        P = solve_discrete_are(At, Bt, Q, [[r_jerk]])
        S = r_jerk + (Bt.T @ P @ Bt).item()
        K = (Bt.T @ P @ At).ravel() / S
        self.Gi, self.Gx = K[0], K[1:]
        closed = (At - Bt @ K[None]).T
        self.Gd = np.zeros(self.n)
        X = P[:, 0].copy()
        for j in range(self.n):
            self.Gd[j] = Bt[:, 0] @ X / S
            X = closed @ X

    def generate(self, zmp_ref: np.ndarray, x0=None):
        """Track zmp_ref (T, 2). Returns CoM position, velocity, acceleration and ZMP."""
        zmp_ref = np.asarray(zmp_ref, dtype=float)
        T = len(zmp_ref)
        padded = np.vstack([zmp_ref, np.repeat(zmp_ref[-1:], self.n + 1, axis=0)])
        x = np.zeros((3, zmp_ref.shape[1]))
        x[0] = zmp_ref[0]
        if x0 is not None:
            x[: len(x0)] = x0
        out = np.zeros((T, 3, zmp_ref.shape[1]))
        zmp = np.zeros_like(zmp_ref)
        integral = np.zeros(zmp_ref.shape[1])
        for k in range(T):
            out[k], zmp[k] = x, self.C @ x
            integral += zmp[k] - zmp_ref[k]
            u = -self.Gi * integral - self.Gx @ x + self.Gd @ padded[k + 1 : k + 1 + self.n]
            x = self.A @ x + np.outer(self.B, u)
        return out[:, 0], out[:, 1], out[:, 2], zmp
