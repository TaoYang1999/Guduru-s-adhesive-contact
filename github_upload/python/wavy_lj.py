"""Dimensionless Lennard-Jones law."""


def wavy_lj(H):
    """Surface interaction p(H), Eq. (10), and its derivative p'(H), Eq. (26)."""
    a = 1 / (1 + H)
    p = 8 / 3 * (a**9 - a**3)
    dp = 8 * (a**4 - 3 * a**10)
    return p, dp
