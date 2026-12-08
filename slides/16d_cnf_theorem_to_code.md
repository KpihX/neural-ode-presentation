---
kind: build
status: final
steps: s16d_code_1, s16d_code_2, s16d_code_3
caption: Our implementation (notebook 03b): JAX x64, diffrax Dopri5 at tolerance 1e-5, BacksolveAdjoint, 64 gated planar units.
---

# From Theorem to Code: One Augmented ODE, Two Directions

> We integrate [z, log p] backward to evaluate densities and forward to sample, with the same network f.

## Notes

Click 1: to evaluate the density of a data point, we start from x at time 1 and integrate the augmented state backward to time 0. We get the base point and the integral of the trace, and log q of x follows. In code, this is one diffrax call with the backsolve adjoint, Algorithm 1 of the paper. Click 2: to sample, we integrate forward from Gaussian points: same network, same cost, where a discrete planar flow has no closed-form inverse. Click 3: training is maximum likelihood with Adam, and each backward pass solves the costate equation of the next slide. The learning curves already show the continuous flow, in green, converging faster and lower than the planar flow, in red.
