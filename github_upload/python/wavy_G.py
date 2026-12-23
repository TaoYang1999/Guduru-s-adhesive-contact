"""Antiderivative of the half-space kernel."""

import numpy as np
from scipy.special import ellipe, ellipk


def wavy_G(k):
    """Function G(k), Eq. (15), with k = t/r. The limit at k = 1 is G(1) = 2/pi."""
    m = 4 * k / (1 + k) ** 2          # SciPy uses the parameter m = kappa^2
    G = np.full(k.shape, 2 / np.pi)
    i = k != 1
    G[i] = ((1 + k[i]) * ellipe(m[i]) - (1 - k[i]) * ellipk(m[i])) / np.pi
    return G
