"""Pull-off force on a refined mesh (Section 4.2, Table 3)."""

import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar

from wavy_fscm_model import wavy_fscm_model
from wavy_fscm_residual import (bordered_matrix, total_load,
                                wavy_fscm_jacobian, wavy_fscm_residual)


def refine_pull_off(model, curve, dr, r_max):
    """Pull-off force on the mesh (dr, r_max), starting from a path on a coarser mesh.

    Near pull-off the gap of one cell is prescribed instead of delta, and P is
    minimized with respect to this gap.
    """
    k = np.argmin(curve.P)

    # Control cell: the cell whose gap changes fastest near pull-off
    change = np.abs(curve.U[k + 3, :-1] - curve.U[k - 3, :-1])
    H = curve.U[k, :-1]
    change[(H < 0.05) | (H > 5)] = 0
    r_control = model.centre[np.argmax(change)]

    fine = wavy_fscm_model(dr, model.A, model.mu, model.lam, r_max)
    m = np.argmin(np.abs(fine.centre - r_control))

    # Initial guesses: states near pull-off, interpolated to the new mesh
    guesses = []
    for u in curve.U[k - 8:k + 9]:
        H, delta = u[:-1], u[-1]
        w_old = H + delta - model.zc                               # surface deformation
        w_new = interp1d(model.centre, w_old, fill_value="extrapolate")(fine.centre)
        outside = fine.centre > model.centre[-1]
        w_new[outside] = w_old[-1] * model.centre[-1] / fine.centre[outside]
        guesses.append(np.append(fine.zc - delta + w_new, delta))
    guesses = np.array(guesses)

    result = minimize_scalar(lambda gap: load_at_gap(fine, guesses, m, gap),
                             bounds=(guesses[:, m].min(), guesses[:, m].max()),
                             method="bounded", options={"xatol": 2e-8})
    return -result.fun


def load_at_gap(model, guesses, m, gap):
    """Load P of the equilibrium state in which cell m has the prescribed gap."""
    u = guesses[np.argmin(np.abs(guesses[:, m] - gap))]
    row = np.zeros(model.n + 1)
    row[m] = 1
    for _ in range(24):
        F = np.append(wavy_fscm_residual(model, u), u[m] - gap)
        if np.max(np.abs(F)) < 3e-10:
            break
        u = u - np.linalg.solve(bordered_matrix(wavy_fscm_jacobian(model, u), row), F)
    return total_load(model, u)
