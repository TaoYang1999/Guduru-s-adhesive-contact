"""Condition number of the Jacobian on the fold at the pull-off point (Fig. 4)."""

from types import SimpleNamespace

import numpy as np

from wavy_fscm_curve import weighted_norm
from wavy_fscm_residual import bordered_matrix, wavy_fscm_jacobian


def fold_condition(model, curve, disp):
    """Compare the arc-length method (curve) with displacement control (disp).

    Each method is evaluated at its own equilibrium states. The position on the
    path is given by the arc length s, measured from the start of the path.
    """
    w = model.w

    # Limit points k1 and k2 of the fold just before the pull-off point
    k_limit = limit_points(curve.delta)
    k_pull = np.argmin(curve.P)
    k2 = k_limit[k_limit < k_pull][-1]
    k1 = k_limit[k_limit < k2][-1]
    k_end = k2 + 35

    # States of displacement control before and after the jump at k1
    j = np.where(disp.jump)[0]
    U1 = disp.U[j[0]:j[1]]
    U2 = disp.U[j[1]:j[2]]
    U2 = U2[U2[:, -1] <= curve.delta[k_end]]

    # First arc-length states after the two landing points
    land1 = np.where(curve.delta[:k1 + 1] < U1[0, -1])[0][-1] + 1
    land2 = np.where(curve.delta[:k_end + 1] < U2[0, -1])[0][-1] + 1

    # Arc length of all states
    s = path_length(curve.U, w)
    s1 = s[land1] - weighted_norm(curve.U[land1] - U1[0], w) + path_length(U1, w)
    s2 = s[land2] - weighted_norm(curve.U[land2] - U2[0], w) + path_length(U2, w)

    # Arc-length method: bordered matrix, Eq. (31)
    cond_arc = []
    for k in range(land1, k_end + 1):
        J = wavy_fscm_jacobian(model, curve.U[k])
        du = curve.U[k] - curve.U[k - 1]
        tau = np.linalg.solve(bordered_matrix(J, du * w), np.append(np.zeros(model.n), 1))
        tau = tau / weighted_norm(tau, w)
        cond_arc.append(np.linalg.cond(bordered_matrix(J, tau * w)))

    # Displacement control: R_H, Eq. (25)
    cond_1 = [np.linalg.cond(wavy_fscm_jacobian(model, u)) for u in U1]
    cond_2 = [np.linalg.cond(wavy_fscm_jacobian(model, u)) for u in U2]

    return SimpleNamespace(s_arc=s[land1:k_end + 1], cond_arc=np.array(cond_arc),
                           s_disp=[s1, s2],
                           cond_disp=[np.array(cond_1), np.array(cond_2)],
                           s_limit=[s[k1], s[k2]], s_land=s2[0])


def limit_points(delta):
    """Indices of the states where delta changes between increasing and decreasing."""
    return np.where(np.diff(np.sign(np.diff(delta))) != 0)[0] + 1


def path_length(U, w):
    """Arc length along the states U, with s = 0 at the first state."""
    steps = np.sqrt(np.sum(w * np.diff(U, axis=0)**2, axis=1))
    return np.append(0, np.cumsum(steps))
