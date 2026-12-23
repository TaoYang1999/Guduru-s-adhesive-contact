# Guduru's adhesive contact problem

Python code for the report. Requires NumPy, SciPy and Matplotlib.

Run `python main.py`. It prints Tables 2 and 3 and the numbers quoted in Section 4, and saves `fig3.pdf` and `fig4.pdf`.

| File | Content |
|---|---|
| `main.py` | Main script: computations and figures |
| `wavy_lj.py` | Lennard-Jones law and its derivative, Eqs. (10) and (26) |
| `wavy_G.py` | Function G(k) of the kernel antiderivative, Eq. (15) |
| `wavy_fscm_model.py` | Mesh, influence matrix, indenter profile, weights, Eqs. (21)-(23), (27) |
| `wavy_fscm_residual.py` | Residual and Jacobian, Eqs. (24) and (25) |
| `wavy_fscm_curve.py` | Pseudo-arc-length method, Algorithm 1 |
| `wavy_fscm_displacement.py` | Displacement control |
| `fold_condition.py` | Condition numbers on one fold, Fig. 4 |
| `refine_pull_off.py` | Pull-off force on refined meshes, Table 3 |
| `verify_wavy_fig3.py` | Checks of the kernel antiderivative and the Jacobian |
