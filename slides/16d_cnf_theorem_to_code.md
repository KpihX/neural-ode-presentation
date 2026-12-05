---
kind: build
status: final
steps: s16d_code_1, s16d_code_2, s16d_code_3
caption: Our implementation (notebook 03b): JAX x64, diffrax Dopri5 at tolerance 1e-5, BacksolveAdjoint, 64 gated planar units.
---

# From Theorem to Code: One Augmented ODE, Two Directions

> We integrate [z, log p] backward to evaluate densities and forward to sample, with the same network f.

## Notes

Click 1: to evaluate the density of a data point x, we start from x at time 1 with a log-density change of zero and integrate the augmented system backward to time 0. We obtain the base point z of 0 and Delta, the integral of the trace along the path, and log q of x is log p0 of z of 0 minus Delta. In code, this is one diffrax solve with the backsolve adjoint, Algorithm 1 of the paper. Click 2: to sample, we do the opposite: draw a Gaussian point and integrate forward. Same network, same cost, while a discrete planar flow has no closed-form inverse. Click 3: training is plain maximum likelihood on fresh batches of two moons, with Adam, and the backward pass of each step is the costate equation of the next slide. The learning curves already show the outcome: the continuous flow, in green, converges faster and lower than the planar flow, in red.
