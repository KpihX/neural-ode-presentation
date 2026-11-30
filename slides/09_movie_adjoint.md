---
kind: movie
status: final
movie: anim_adjoint_sweep
formula: H = L + λᵀf  |  ȧ = −aᵀ ∂f/∂z  |  one augmented backward solve in O(1) memory
caption: Forward trajectory, then reverse augmented adjoint sweep accumulating dL/dtheta in O(1) memory.
---

# Forward Once, Backward Once

> The blue dot goes from t0 to t1; the coral dot returns with the costate attached.

## Notes

Watch the two phases of the loop. First the blue dot integrates the state forward and stores only the final value. Then the coral dot returns from t1 to t0, carrying the adjoint and accumulating the gradient contribution at each step. The right panel shows that accumulation growing while the retained memory stays flat at 56 bytes. Our JAX x64 check puts Algorithm 1 within 3.92e-12 relative error of differentiating an RK4 solver directly, so this is not an approximation trade-off. It is the same gradient with a different memory profile.
