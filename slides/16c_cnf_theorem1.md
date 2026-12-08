---
kind: build
status: final
steps: s16c_thm_1, s16c_thm_2, s16c_thm_3
caption: Chen et al. (2018), Theorem 1, Eq. 8 to 10 and Appendix A; numerical checks from notebook 03a (JAX x64).
---

# Theorem 1: The Determinant Becomes a Trace

> In continuous time, ∂log p(z(t))/∂t = −tr(∂f/∂z): the divergence of f replaces the Jacobian determinant.

## Notes

Click 1: let the layers become a continuous flow dz/dt = f, as in Part I. How does the density evolve along a particle? With f(z) = z, particles spread out, the same mass covers more area, so the density drops, here at rate 2, the trace of the Jacobian. Click 2: that is Theorem 1: the time derivative of log p is minus the trace of df/dz, the divergence of the field. The reason is Jacobi's formula: over a tiny step, log det of I plus epsilon A is epsilon times trace A, and we measured the expected slope of 2. On a linear flow, the solver recovers the exact log-density to machine precision. Click 3: what the trace buys: a cost linear in the width, and no need for an invertible field, since by Picard-Lindelöf paths never cross. A nonlinear flow still integrates to exactly one, and one augmented ODE on z and log p gives densities and samples at once.
