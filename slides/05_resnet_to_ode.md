---
kind: build
status: final
steps: s05_resnet_1, s05_resnet_2, s05_resnet_3
caption: x64 equivalence gives max absolute difference 0.0; observed Euler order 1.00 versus RK4 4.00.
---

# Intuition: a ResNet IS Forward Euler

> h(k+1) = h(k) + f(h(k), theta_k) with dt = 1. Let the step size go to zero.

## Notes

Click 1: write one residual block as h(k+1) = h(k) + f(h(k), theta_k). That is forward Euler with step size one. Our JAX x64 check confirms the two computations agree to a maximum absolute difference of exactly 0.0. Click 2: the course already measured this in the first lab. On the double integrator, Euler shows order 0.9989, which we round to 1.00, while RK4 shows order 3.996, which we round to 4.00. The discrete network is a first-order solver in disguise. Click 3: replace the fixed jump by a differential equation, dz/dt = f(z, t, theta). Depth becomes the time axis, and any adaptive solver can choose its own step. That is the neural ODE.
