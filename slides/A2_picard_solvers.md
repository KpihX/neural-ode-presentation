---
kind: figure
status: final
annexe: true
chrome: true
figure: a02_picard_solvers
caption: Picard-Lindelof conditions beside the observed Euler and RK4 convergence orders.
---

# Annex A2 · Picard-Lindelof and the Solver Ladder

> Existence, uniqueness, and the empirical order of the integrators we compared.

## Notes

Backup on well-posedness and numerics. The four conditions are continuity in time, Lipschitz continuity in the state, linear growth to prevent finite-time blow-up, and the resulting invertible flow. Beside them are the measured orders from the double integrator: Euler at 0.9989 and RK4 at 3.996. The neural ODE inherits both stories: a well-posed flow needs the first set, and a trustworthy numerical solution needs the second.
