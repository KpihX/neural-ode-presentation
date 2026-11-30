---
kind: figure
status: final
annexe: true
chrome: true
figure: a01_adjoint_proof
caption: Full derivation: Lagrangian, integration by parts, stationarity, and the augmented backward ODE.
---

# Annex A1 · Full Adjoint Derivation

> From the constrained objective to Algorithm 1, in five explicit steps.

## Notes

Backup for a jury question on the adjoint proof. We form a Lagrangian with a multiplier for the dynamics constraint, integrate the constraint term by parts, and read off stationarity: the multiplier obeys the adjoint equation with a terminal condition at the final time, and its integral against df/dtheta is the parameter gradient. The last line packages the state, the costate and the gradient accumulator into the single augmented ODE that Algorithm 1 integrates backwards.
