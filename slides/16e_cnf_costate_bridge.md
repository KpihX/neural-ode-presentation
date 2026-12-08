---
kind: build
status: final
steps: s16e_costate_1, s16e_costate_2, s16e_costate_3
caption: Costate by backpropagation through 60 RK4 steps of our trained CNF; adjoint versus RecursiveCheckpointAdjoint at tolerance 1e-10 (notebook 03c).
---

# Course Bridge: Training a CNF Is an Optimal Control Problem

> State (z, log p), control θ, terminal cost −log q(x): the adjoint is the Pontryagin costate, and a_ℓ ≡ 1.

## Notes

Click 1: here is the bridge with the course. For one data point, the state is z with ell, the log-density change; the dynamics are f and minus the trace; the parameters are the control; and minus log q of x is a terminal cost. Training finds the field that transports the Gaussian onto the data at minimum terminal cost: exactly the structure of the course, with learned dynamics instead of a physical model. Click 2: so we apply Pontryagin. With H = a transpose F, the adjoint method is exactly the state and costate equations, and the gradient is minus the integral of dH/dtheta. Two facts not written in the paper follow: F does not depend on ell, so the costate of ell is constant, equal to 1; and the costate of z gets an extra term, the gradient of the trace. Click 3: we checked both on our trained model: the costate of log p stays exactly at 1, and the adjoint gradient matches backpropagation through the solver to one part in a billion. A last link: the Eulerian alternative, the Liouville equation on a grid, needs a number of cells exponential in the dimension, the same curse as dynamic programming, while following particles needs one ODE per point.
