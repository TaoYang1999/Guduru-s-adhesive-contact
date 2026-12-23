"""Checks of the kernel antiderivative and of the Jacobian."""

import numpy as np
from scipy.integrate import quad
from scipy.special import ellipk

from wavy_fscm_residual import wavy_fscm_jacobian, wavy_fscm_residual
from wavy_G import wavy_G


def verify_wavy_fig3(model, curve):
    # Antiderivative, Eq. (17): compare with numerical integration of the singular kernel
    def kernel(t, r):
        m = min(4 * r * t / (r + t)**2, 1 - 1e-16)
        return 4 / np.pi * t / (r + t) * ellipk(m)

    print("Kernel antiderivative")
    for r, b in [(0.12, 0.8), (0.8, 0.4), (0.4, 0.4)]:
        if r < b:
            numerical = quad(kernel, 0, r, args=(r,))[0] + quad(kernel, r, b, args=(r,))[0]
        else:
            numerical = quad(kernel, 0, b, args=(r,))[0]
        exact = 2 * r * wavy_G(np.array([b / r]))[0]
        print(f"  r = {r:.2f}, b = {b:.2f}: difference {abs(numerical - exact):.1e}")

    # Jacobian, Eq. (25): compare with central differences at the pull-off point
    u = curve.U[np.argmin(curve.P)]
    d = np.random.default_rng(1).standard_normal(model.n + 1)
    h = 1e-5
    numerical = (wavy_fscm_residual(model, u + h * d)
                 - wavy_fscm_residual(model, u - h * d)) / (2 * h)
    exact = wavy_fscm_jacobian(model, u) @ d[:-1] + d[-1]
    difference = np.max(np.abs(numerical - exact)) / np.max(np.abs(exact))
    print(f"Jacobian: relative difference {difference:.1e}")
