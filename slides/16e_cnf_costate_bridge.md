---
kind: build
status: final
steps: s16e_costate_1, s16e_costate_2, s16e_costate_3
caption: Costate by backpropagation through 60 RK4 steps of our trained CNF; adjoint versus RecursiveCheckpointAdjoint at tolerance 1e-10 (notebook 03c).
---

# Course Bridge: Training a CNF Is an Optimal Control Problem

> State (z, log p), control θ, terminal cost −log q(x): the adjoint is the Pontryagin costate, and a_ℓ ≡ 1.

## Notes

Click 1: here is the bridge with the course. For one data point, the computation we just saw is a controlled dynamical system. The state is z together with ell, the accumulated log-density change; the dynamics are f for z and minus the trace for ell; the parameters theta are the control, made time-varying by the gates; and minus log q of x is a terminal cost. Training a CNF means finding the vector field that transports the Gaussian onto the data at minimum terminal cost. Click 2: so we apply Pontryagin. With the Hamiltonian H = a transpose F, the state and costate equations are exactly the adjoint method, and the gradient is minus the integral of dH/dtheta. The structure gives two facts not written in the paper: since F does not depend on ell, the costate of ell is constant, equal to 1; and the costate of z gets an extra term, the gradient of the trace. Click 3: we checked both on our trained model. The costate of log p stays exactly at 1, and the adjoint gradient matches backpropagation through the solver to about one part in a billion. Finally, the Eulerian alternative, the Liouville PDE on a grid, needs a number of cells exponential in the dimension, the curse we met with dynamic programming; following particles needs one ODE of size D plus 1.
