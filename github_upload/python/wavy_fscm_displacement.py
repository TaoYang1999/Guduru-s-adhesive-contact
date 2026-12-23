"""Displacement control, for comparison with the arc-length method (Section 4.1)."""

from types import SimpleNamespace

import numpy as np

from wavy_fscm_residual import total_load, wavy_fscm_jacobian, wavy_fscm_residual

TOL = 1e-8
MIN_STEP = 1e-6


def wavy_fscm_displacement(model, delta_start, delta_end, step_0):
    """Increase delta from delta_start to delta_end with the load step step_0.

    The step is halved when Newton's method fails. At a limit point the solution
    jumps to another stable branch, which is found by relaxation.
    Returns U (states as rows), delta, P and jump (True for a state after a jump).
    """
    delta = delta_start
    H, _ = newton_fixed_delta(model, model.zc - delta, delta)
    U = [np.append(H, delta)]
    jump = [False]

    step = step_0
    while delta < delta_end:
        H_new, converged = newton_fixed_delta(model, H, delta + step)
        if converged:
            H = H_new
            delta = delta + step
        elif step > MIN_STEP:
            step = step / 2
            continue
        else:
            delta = delta + step_0 / 10
            H = relax(model, H, delta)
            step = step_0
        U.append(np.append(H, delta))
        jump.append(not converged)

    U = np.array(U)
    P = np.array([total_load(model, u) for u in U])
    return SimpleNamespace(U=U, delta=U[:, -1], P=P, jump=np.array(jump))


def newton_fixed_delta(model, H, delta):
    """Newton's method for R(H) = 0 with delta fixed, at most 10 iterations."""
    for _ in range(11):
        u = np.append(H, delta)
        R = wavy_fscm_residual(model, u)
        if np.max(np.abs(R)) < TOL:
            return H, True
        H = H - np.linalg.solve(wavy_fscm_jacobian(model, u), R)
    return H, False


def relax(model, H, delta):
    """Integrate dH/dt = -R(H) with the implicit Euler method until R = 0."""
    dt = 0.05
    for _ in range(5000):
        u = np.append(H, delta)
        R = wavy_fscm_residual(model, u)
        if np.max(np.abs(R)) < TOL:
            return H
        dH = np.linalg.solve(np.eye(model.n) / dt + wavy_fscm_jacobian(model, u), -R)
        change = np.max(np.abs(dH))
        if change > 0.1:
            dt = dt / 2
        else:
            H = H + dH
            if change < 0.03:
                dt = min(1.5 * dt, 5)
    raise RuntimeError("The relaxation did not converge.")
