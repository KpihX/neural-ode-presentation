---
kind: movie
status: final
movie: anim_pendulum_rollout
formula: Large-angle rollout (θ₀ = 2.2 rad): Truth (RK4)  |  Lab 2 Discrete NN  |  Chen et al. ODE  |  Our pH-ODE (68 params)
caption: Real JAX x64 trajectories from Notebook 02: live swinging pendulum, angle θ(t), and mechanical energy E(t).
---

# Seeing the 3-Way Gap in Motion

> Watch Lab 2 and vanilla Neural ODE drift in phase and invent energy, while our pH-ODE tracks truth and E(t) exactly.

## Notes

This looping animation plots the actual verified JAX x64 rollout from Notebook 02 starting at a large swing of 2.2 radians. On the left, the four pendulum rods swing live. In the middle, the angle trajectory shows Lab 2's discrete network and Chen et al.'s unconstrained Neural ODE drifting out of phase while our 68-parameter pH-ODE stays locked onto the black ground-truth curve. On the right, the mechanical energy E(t) makes the physics visible: both black-box baselines oscillate and create forbidden energy, whereas our Port-Hamiltonian ODE decays monotonically right on top of the true physical energy curve.
