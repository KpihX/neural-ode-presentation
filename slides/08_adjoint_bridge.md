---
kind: build
status: final
steps: s08_adjoint_1, s08_adjoint_2, s08_adjoint_3, s08_adjoint_4
caption: Chen et al. (2018), Algorithm 1: 1 forward ODESolve + 1 augmented backward ODESolve = exact gradient in O(1) memory.
---

# Adjoint Sensitivity Method: Algorithm 1

> Define a(t) = ∂L/∂z(t), derive Eq. 4-5, then solve ODESolve(s₀, aug_dynamics, t₁, t₀, θ).

## Notes

Click 1: start from Equation 3 of the paper. The forward pass computes z(t1) = ODESolve(z(t0), f, t0, t1, theta) and evaluates the scalar loss L(z(t1)). To optimize theta without storing intermediate solver states, we define the adjoint state a(t) = dL/dz(t), initialized at the stop time by a(t1) = dL/dz(t1). Click 2: Equation 4 shows that the adjoint obeys a backward ODE in state, da/dt = -a(t)^T df/dz, the continuous-time analog of the chain rule. Equation 5 gives the parameter gradient as a second backward integral, dL/dtheta = -integral from t1 to t0 of a(t)^T df/dtheta dt. Click 3: Algorithm 1 packs z(t), a(t), and the parameter gradient accumulator into a single augmented state starting at s0 = [z(t1), dL/dz(t1), 0_|theta|], driven by aug_dynamics([z(t), a(t), .], t, theta) = [f, -a^T df/dz, -a^T df/dtheta], where both vector-Jacobian products cost roughly one evaluation of f. Click 4: one complete learning step therefore reduces to just two black-box ODESolve calls: forward ODESolve(z(t0), f, t0, t1, theta), then backward ODESolve(s0, aug_dynamics, t1, t0, theta) returning [z(t0), dL/dz(t0), dL/dtheta] in O(1) memory, followed by the parameter update.
