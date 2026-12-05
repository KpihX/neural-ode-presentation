---
kind: figure
status: final
annexe: true
figure: a06_cnf_checks
caption: Every Part II number, read from notebooks 03a, 03b and 03c (metrics.json, JAX x64).
---

# Annex A6 · CNF Implementation Checks

> Theorem 1, mass conservation, the closed-form trace, the costate of log p and the adjoint gradient, all verified.

## Notes

Backup for questions on Part II. Theorem 1 matches the closed form on a linear flow to machine precision, and a nonlinear flow still integrates to one. The planar trace matches automatic differentiation, both learned densities integrate to one, the costate of log p is exactly one at every step as Pontryagin predicts, and the adjoint gradient equals backpropagation through the solver. The last rows give test likelihoods, parameter counts, solver steps and the tolerance trade-off.
