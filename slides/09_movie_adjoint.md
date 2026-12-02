---
kind: movie
status: final
movie: anim_adjoint_sweep
formula: Forward: ODESolve(z(t₀), f, t₀, t₁, θ)  |  Backward: ODESolve(s₀, aug_dynamics, t₁, t₀, θ)  in O(1) memory
caption: Forward trajectory t₀ -> t₁, then reverse augmented solve ODESolve(s₀, aug_dynamics, t₁, t₀, θ) in O(1) memory.
---

# Forward Once, Backward Once

> Watch the forward ODESolve discard activations, then the reverse augmented solve carry a(t) and accumulate ∂L/∂θ.

## Notes

Watch the two phases of Algorithm 1 in motion. First, the blue dot runs the forward call ODESolve(z(t0), f, t0, t1, theta) and keeps only the terminal state z(t1), discarding all intermediate states. Second, the coral dot runs the single reverse call ODESolve(s0, aug_dynamics, t1, t0, theta) from t1 back to t0, reconstructing z(t) on the fly while carrying the adjoint vector a(t) and accumulating the parameter gradient dL/dtheta. On the right, the gradient integral converges to the exact value while retained activation memory stays flat at O(1) instead of growing linearly with depth.
