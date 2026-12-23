"""Pseudo-arc-length continuation of the equilibrium path (Section 3.2, Algorithm 1)."""

from types import SimpleNamespace

import numpy as np

from wavy_fscm_residual import (bordered_matrix, total_load,
                                wavy_fscm_jacobian, wavy_fscm_residual)
from wavy_lj import wavy_lj

# Parameters of the solver (Table 1)
DS_0 = 0.08                       # initial step length
DS_MIN, DS_MAX = 2e-5, 0.12       # minimum and maximum step length
DH_MAX, DP_MAX = 0.4, 0.16        # maximum change of gaps and tractions per step
EPS_MAX = 0.30                    # maximum relative deviation from the predictor
GROW, SHRINK = 1.18, 0.8          # step growth and reduction factors
EPS_GROW, DP_GROW = 0.06, 0.09    # thresholds for step growth
EPS_SHRINK = 0.20                 # threshold for step reduction
TOL = 1e-8                        # Newton tolerance
MAX_ITER = 25                     # maximum number of Newton iterations

DELTA_START = -25.0


def weighted_norm(v, w):
    """Weighted norm, Eq. (27)."""
    return np.sqrt(np.sum(w * v**2))


def wavy_fscm_curve(model):
    """Follow the path from the separated state until delta/mu > 5.6 and P > 4.5.

    Returns one entry per equilibrium state:
    U (states as rows), delta, P, res (residual), n_newton, ds (step length).
    """
    n, w = model.n, model.w
    u = initial_state(model)

    # Initial direction: increasing delta
    tau = np.append(np.linalg.solve(wavy_fscm_jacobian(model, u), -np.ones(n)), 1)
    tau = tau / weighted_norm(tau, w)

    ds = DS_0
    n_iter = 0
    U, P, res, n_newton, ds_list = [], [], [], [], []

    while True:
        U.append(u)
        P.append(total_load(model, u))
        res.append(np.max(np.abs(wavy_fscm_residual(model, u))))
        n_newton.append(n_iter)
        ds_list.append(ds)
        if u[-1] / model.mu > 5.6 and P[-1] > 4.5:
            break

        # Unit tangent, Eq. (29)
        M = bordered_matrix(wavy_fscm_jacobian(model, u), tau * w)
        tau = np.linalg.solve(M, np.append(np.zeros(n), 1))
        tau = tau / weighted_norm(tau, w)

        # Predictor and corrector; the step is halved until it is accepted
        accepted = False
        while not accepted:
            u_pred = u + ds * tau
            u_new, n_iter, converged = newton_corrector(model, u_pred, tau)
            if converged:
                dH = np.max(np.abs(u_new[:-1] - u[:-1]))
                dp = np.max(np.abs(wavy_lj(u_new[:-1])[0] - wavy_lj(u[:-1])[0]))
                eps = weighted_norm(u_new - u_pred, w) / ds                  # Eq. (32)
                accepted = dH <= DH_MAX and dp <= DP_MAX and eps <= EPS_MAX  # Eqs. (33)-(35)
            if not accepted:
                ds = ds / 2
                if ds < DS_MIN:
                    raise RuntimeError("The step length is smaller than DS_MIN.")
        u = u_new

        # Step length update, Eq. (36)
        if eps < EPS_GROW and dp < DP_GROW:
            ds = min(GROW * ds, DS_MAX)
        elif eps > EPS_SHRINK:
            ds = SHRINK * ds

    U = np.array(U)
    return SimpleNamespace(U=U, delta=U[:, -1], P=np.array(P), res=np.array(res),
                           n_newton=np.array(n_newton), ds=np.array(ds_list))


def initial_state(model):
    """Separated state at DELTA_START, computed by Newton's method with delta fixed."""
    u = np.append(model.zc - DELTA_START, DELTA_START)
    for _ in range(20):
        R = wavy_fscm_residual(model, u)
        if np.max(np.abs(R)) < 2e-10:
            break
        u[:-1] -= np.linalg.solve(wavy_fscm_jacobian(model, u), R)
    return u


def newton_corrector(model, u_pred, tau):
    """Newton's method for the augmented system F = [R, g] = 0, Eqs. (30)-(31)."""
    row = tau * model.w

    def augmented_residual(u):
        g = row @ (u - u_pred)                                 # hyperplane, Eq. (28)
        return np.append(wavy_fscm_residual(model, u), g)

    u = u_pred
    F = augmented_residual(u)
    for n_iter in range(MAX_ITER + 1):
        error = np.max(np.abs(F))
        if error < TOL:
            return u, n_iter, True

        M = bordered_matrix(wavy_fscm_jacobian(model, u), row)
        du = np.linalg.solve(M, -F)

        # Backtracking line search; the gaps are kept above -0.85
        alpha = 1.0
        found = False
        for _ in range(14):
            u_try = u + alpha * du
            if np.min(u_try[:-1]) > -0.85:
                F_try = augmented_residual(u_try)
                if np.max(np.abs(F_try)) < error:
                    found = True
                    break
            alpha = alpha / 2
        if not found:
            return u, n_iter, False
        u, F = u_try, F_try

    return u, MAX_ITER, False
