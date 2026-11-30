---
kind: build
status: final
steps: s10_gradient_1, s10_gradient_2, s10_gradient_3
caption: Memory stays at 56 B, versus 65,536 B for backprop at L = 4096, a factor of 1170.
---

# Verified JAX x64: Algorithm 1 Matches Exact Autodiff

> Relative error 3.92e-12 versus RK4 AD, 4.79e-12 versus diffrax AD, 5.63e-10 versus finite differences.

## Notes

Click 1: we start from theta0 = (0.6, -0.4, 0.3) and compare four gradients: Algorithm 1, direct autodiff through an RK4 integrator, autodiff through diffrax, and finite differences. The bars are visually indistinguishable at this scale. Click 2: the relative errors tell the real story. Algorithm 1 is within 3.92e-12 of RK4 autodiff and 4.79e-12 of diffrax autodiff. Finite differences are the outlier at 5.63e-10, which is what we expect from a step-size-limited estimate. Click 3: now the memory plot. Backprop retained bytes grow with depth and reach 65,536 at L equals 4096. The adjoint retains 56 bytes at every depth, a factor of 1170. That is the entire reason this method matters for large models.
