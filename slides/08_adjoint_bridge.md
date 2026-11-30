---
kind: build
status: final
steps: s08_adjoint_1, s08_adjoint_2, s08_adjoint_3, s08_adjoint_4
caption: Algorithm 1 integrates the augmented system [z, a, dL/dtheta] backward in a single solve.
---

# The Mandatory Bridge: Costate Is the Neural ODE Adjoint

> Hamiltonian H = L + lambda^T f; costate lambda_dot = -dH/dx; adjoint a_dot = -a^T df/dz.

## Notes

Click 1: here is the course language. Pontryagin defines a Hamiltonian H = L plus lambda transposed times f, and the costate obeys lambda_dot = -dH/dx. The costate is the gradient of the objective with respect to the state. Click 2: here is the paper language. The neural ODE adjoint is a of t equals dL/dz of t, it obeys a_dot = -a transposed times df/dz, and the parameter gradient is minus the integral of a transposed times df/dtheta. These are the same equation. Click 3: both need a terminal condition at the final time, a(T) = dL/dz(T), and both are integrated backwards from t1 to t0. The reverse arrow is not a trick; it is the adjoint equation running in reverse time. Click 4: Algorithm 1 packages z, the adjoint a, and the accumulated gradient into one augmented ODE and integrates that system backward once. That single solve is why memory is constant.
