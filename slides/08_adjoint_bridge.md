---
kind: build
status: final
steps: s08_adjoint_1, s08_adjoint_2, s08_adjoint_3, s08_adjoint_4
caption: Algorithm 1: 1 forward ODE + 1 augmented 3-block backward ODE = one full learning step in O(1) memory.
---

# Algorithm 1: One Meta-ODE for the Entire Learning Step

> Define the adjoint a(t) = ∂L/∂z(t), derive its backward ODEs in z and θ, then pack all three into a single augmented solve.

## Notes

Click 1: start with the base forward ODE, dz/dt = f(z, t, theta), integrated from t0 to t1 to obtain z(t1) and the scalar loss L(z(t1)). To train theta without storing intermediate solver states, we define the adjoint state a(t) = dL/dz(t), the instantaneous sensitivity of the loss to the hidden state, initialized at the terminal boundary a(t1) = dL/dz(t1). Click 2: by the chain rule in continuous time, this adjoint obeys a backward ODE in state, da/dt = -a^T df/dz, and the parameter gradient obeys a second backward integral, dL/dtheta = -integral from t1 to t0 of a^T df/dtheta dt. Because both depend on z(t), we also reconstruct z(t) backward from z(t1) using the original dynamics f. Click 3: the key algorithmic insight of Chen et al. is to stack all three quantities, z(t), a(t), and the gradient accumulator a_theta(t), into one 3-component augmented state s(t). Its time derivative is a single vector field computed cheaply via vector-Jacobian products. Click 4: therefore, one complete training step reduces to just two calls to a black-box ODESolve: one forward solve to get z(t1), and one augmented backward solve of the meta-ODE from t1 to t0 to get the exact gradient dL/dtheta in O(1) memory, followed by a standard parameter update.
