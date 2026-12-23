"""Discrete model of the wavy adhesive contact (Section 3.1)."""

from types import SimpleNamespace

import numpy as np

from wavy_G import wavy_G


def wavy_fscm_model(dr, A, mu, lam, r_max):
    """Build the mesh, the compliance matrix and the indenter profile.

    dr     mesh size on [0, 7.5]; the mesh size on [7.5, r_max] is 0.05
    A, lam amplitude and wavelength of the waviness
    mu     Tabor parameter
    r_max  truncation radius
    """
    r_fine = np.linspace(0, 7.5, round(7.5 / dr) + 1)
    r_coarse = np.linspace(7.5, r_max, round((r_max - 7.5) / 0.05) + 1)
    r = np.concatenate([r_fine, r_coarse[1:]])
    N = len(r)

    # Influence matrix, Eq. (21)
    B = np.zeros((N, N - 1))
    B[0] = 2 * mu**1.5 * np.diff(r)
    for i in range(1, N):
        B[i] = 2 * mu**1.5 * r[i] * np.diff(wavy_G(r / r[i]))

    # Indenter profile, Eq. (9)
    z = r**2 / 2 + A * (1 - np.cos(2 * np.pi * r / lam))

    model = SimpleNamespace()
    model.A = A
    model.mu = mu
    model.lam = lam
    model.r = r
    model.n = N - 1                                      # number of cells
    model.centre = (r[:-1] + r[1:]) / 2                  # cell centres
    model.C = (B[:-1] + B[1:]) / 2                       # cell compliance matrix, Eq. (22)
    model.zc = (z[:-1] + z[1:]) / 2                      # cell profile, Eq. (22)
    model.a = np.diff(r**2)                              # load weights, Eq. (23)
    model.w = np.append(np.diff(r) / r_max, 1)           # weights of the norm, Eq. (27)
    return model
