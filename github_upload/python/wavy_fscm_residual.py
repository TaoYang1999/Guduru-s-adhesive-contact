"""Discrete equilibrium equations. The unknowns are u = [H_1, ..., H_n, delta]."""

import numpy as np

from wavy_lj import wavy_lj


def wavy_fscm_residual(model, u):
    """Residual R, Eq. (24)."""
    H, delta = u[:-1], u[-1]
    p, _ = wavy_lj(H)
    return H + delta - model.zc - model.C @ p


def wavy_fscm_jacobian(model, u):
    """Jacobian R_H, Eq. (25)."""
    _, dp = wavy_lj(u[:-1])
    return np.eye(model.n) - model.C * dp


def total_load(model, u):
    """Total load P, Eq. (23)."""
    p, _ = wavy_lj(u[:-1])
    return model.a @ p


def bordered_matrix(J, row):
    """Matrix [[J, 1], [row]], where the column of ones is dR/d(delta)."""
    ones = np.ones((len(J), 1))
    return np.vstack([np.hstack([J, ones]), row])
