---
kind: build
status: final
steps: s16c_thm_1, s16c_thm_2, s16c_thm_3
caption: Chen et al. (2018), Theorem 1, Eq. 8 to 10 and Appendix A; numerical checks from notebook 03a (JAX x64).
---

# Theorem 1: The Determinant Becomes a Trace

> In continuous time, ∂log p(z(t))/∂t = −tr(∂f/∂z): the divergence of f replaces the Jacobian determinant.

## Notes

Click 1: let the planar layers become a continuous flow dz/dt = f(z, t), exactly as Part I did for ResNets. How does the density evolve along one particle? Intuition first, with f(z) = z: particles move away from each other, the same probability mass covers more area, so the density drops. Here the trace of the Jacobian is 2, and log p decreases exactly at rate 2. Click 2: that is Theorem 1, the instantaneous change of variables: the time derivative of log p is minus the trace of df/dz, the divergence of the field. The reason is one line of linear algebra: over a tiny step the Jacobian is I plus epsilon A, and log det of I plus epsilon A is epsilon times trace A up to order epsilon squared; our fit gives a slope of 2.00. On a linear flow, the augmented ODE recovers the closed-form log-density to machine precision. Click 3: what the trace buys. For the planar CNF the trace is a sum of M scalars, linear in the width. The field does not even need to be invertible: by Picard-Lindelöf, from slide 6, paths never cross, and a nonlinear flow still integrates to exactly one.
