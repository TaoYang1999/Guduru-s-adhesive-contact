"""Guduru's adhesive contact problem: computes all results of the report.

Figures 3 and 4 are saved as fig3.pdf and fig4.pdf; Tables 2 and 3 are printed.
"""

import matplotlib.pyplot as plt
import numpy as np

from fold_condition import fold_condition, limit_points
from refine_pull_off import refine_pull_off
from verify_wavy_fig3 import verify_wavy_fig3
from wavy_fscm_curve import wavy_fscm_curve
from wavy_fscm_displacement import wavy_fscm_displacement
from wavy_fscm_model import wavy_fscm_model

mu = 5                     # Tabor parameter
lam = 0.3                  # wavelength of the waviness
r_max = 10                 # truncation radius
dr = 0.01                  # radial mesh size
amplitudes = [0.1, 0.5]    # amplitudes of the waviness

# %% Load-displacement paths with the arc-length method (Fig. 3, Table 2)
F_zhu = [1.662, 2.334]     # pull-off forces of Zhu et al. (2021)
models, curves = [], []
for A, F_ref in zip(amplitudes, F_zhu):
    model = wavy_fscm_model(dr, A, mu, lam, r_max)
    curve = wavy_fscm_curve(model)
    models.append(model)
    curves.append(curve)

    F = -curve.P.min()
    print(f"\nA = {A}: {len(curve.P)} states, {len(limit_points(curve.delta))} limit points")
    print(f"  maximum residual {curve.res.max():.1e}")
    print(f"  Newton iterations: mean {curve.n_newton[1:].mean():.1f}, max {curve.n_newton.max()}")
    print(f"  pull-off force {F:.5f}, Zhu et al. {F_ref}, difference {100 * (F / F_ref - 1):+.3f}%")

# %% Mesh refinement of the pull-off force (Table 3)
dr_list = [0.02, 0.01, 0.005, 0.0025]
F = np.array([[refine_pull_off(models[j], curves[j], d, r_max) for j in range(2)]
              for d in dr_list])
order = np.log2((F[2] - F[1]) / (F[3] - F[2]))

print("\n    dr      A = 0.1    A = 0.5")
for d, row in zip(dr_list, F):
    print(f"{d:7.4f}   {row[0]:.6f}   {row[1]:.6f}")
print(f"  order       {order[0]:.2f}       {order[1]:.2f}")

# %% Effect of the truncation radius
print("\nr_max increased from 10 to 15 (dr = 0.005)")
for j in range(2):
    F_15 = refine_pull_off(models[j], curves[j], 0.005, 15)
    print(f"  A = {amplitudes[j]}: pull-off force changes by {100 * (F_15 / F[2, j] - 1):+.3f}%")

# %% Checks of the kernel antiderivative and the Jacobian
print()
verify_wavy_fig3(models[0], curves[0])

# %% Displacement control
delta_ranges = [(-2 * mu, 4 * mu), (-3 * mu, 5 * mu)]
disps = []
print("\nDisplacement control")
for model, (delta_start, delta_end) in zip(models, delta_ranges):
    disp = wavy_fscm_displacement(model, delta_start, delta_end, 0.01 * mu)
    disps.append(disp)
    print(f"  A = {model.A}: {disp.jump.sum()} jumps, minimum load {disp.P.min():.4f}")

# %% Condition number on the fold at the pull-off point
fold = fold_condition(models[0], curves[0], disps[0])
cond_disp = np.concatenate(fold.cond_disp)
print("\nCondition number on the fold, A = 0.1")
print(f"  displacement control: {cond_disp.min():.1e} to {cond_disp.max():.1e}")
print(f"  arc-length method:    {fold.cond_arc.min():.1e} to {fold.cond_arc.max():.1e}")

# %% Figure 3
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                     "xtick.direction": "in", "ytick.direction": "in"})
blue, red = "#1f5fa8", "#c00000"

fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), layout="constrained")
limits = [(-2, 4, -2, 2), (-3, 5, -3, 4)]
for ax, label, curve, disp, lim in zip(axes, "ab", curves, disps, limits):
    ax.plot(curve.delta / mu, curve.P, color=blue, lw=1, label="arc-length method")
    ax.plot(disp.delta / mu, disp.P, "--", color=red, lw=1, label="displacement control")
    ax.axis(lim)
    ax.set_xticks(range(lim[0], lim[1] + 1))
    ax.set_yticks(range(lim[2], lim[3] + 1))
    ax.set_xlabel(r"$\delta/(\mu z_0)$")
    ax.set_ylabel(r"$P/(\pi R\Delta\gamma)$")
    ax.set_title(f"({label})", loc="left", fontsize=10)
axes[1].legend(loc="upper left", frameon=False)

# Inset: fold at the pull-off point, with the computed states and the limit points
curve = curves[0]
k = limit_points(curve.delta)
inset = axes[0].inset_axes([0.035, 0.545, 0.585, 0.425])
inset.plot(curve.delta / mu, curve.P, color=blue, lw=0.8)
inset.plot(disps[0].delta / mu, disps[0].P, "--", color=red, lw=1)
inset.plot(curve.delta / mu, curve.P, "k.", ms=2.5)
inset.plot(curve.delta[k] / mu, curve.P[k], "ko", ms=6, mfc="none", mew=0.8)
inset.axis((-0.825, -0.46, -1.69, -1.37))
inset.set_xticks([])
inset.set_yticks([])
axes[0].indicate_inset_zoom(inset, edgecolor="gray")
fig.savefig("fig3.pdf")

# %% Figure 4
fig, ax = plt.subplots(figsize=(4.2, 2.6), layout="constrained")
ax.axvspan(fold.s_limit[0], fold.s_land, color="0.93", lw=0)
for s in fold.s_limit:
    ax.axvline(s, color="gray", ls=":", lw=0.8)
    ax.text(s + 0.04, 4e7, "limit point")
ax.text((fold.s_limit[0] + fold.s_land) / 2, 1.5e6, "not reached by\ndisplacement control",
        ha="center", va="center", bbox=dict(facecolor="0.93", edgecolor="none", pad=1))
ax.semilogy(fold.s_disp[0], fold.cond_disp[0], "o--", color=red, ms=2.5, lw=0.9,
            label="displacement control")
ax.semilogy(fold.s_disp[1], fold.cond_disp[1], "o--", color=red, ms=2.5, lw=0.9)
ax.semilogy(fold.s_arc, fold.cond_arc, "s-", color=blue, ms=2.5, lw=0.9,
            label="arc-length method")
ax.axis((58, 63, 1e4, 1e8))
ax.set_xlabel("arc length $s$ along the path")
ax.set_ylabel("condition number")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
fig.savefig("fig4.pdf")
plt.show()
