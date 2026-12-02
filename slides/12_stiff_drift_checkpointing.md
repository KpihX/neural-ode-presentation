---
kind: build
status: final
steps: s12_drift_1, s12_drift_2, s12_drift_3
caption: Our proposal: Dissipative Port-Hamiltonian Neural ODE (pH-ODE) on S¹ x R with 2-stage curriculum (68 parameters).
---

# Our Optimization: Dissipative Port-Hamiltonian Neural ODE

> Bake passivity (dH/dt ≤ 0) and S¹ geometry into the vector field f_θ, then train with 2-stage multiple shooting.

## Notes

Click 1: why did Chen et al.'s vanilla Neural ODE create fake energy and fail out-of-distribution? Because a free MLP vector field knows neither energy conservation nor physical dissipation nor the circular topology of angles. Click 2: drawing on Port-Hamiltonian Neural ODEs, we structure the learned vector field as dx/dt = (J - R_theta) grad H_theta(x), where J is skew-symmetric, R_theta = diag(0, softplus(r)) is positive semidefinite, and H_theta(theta, omega) = 0.5 omega^2 + V_theta(sin theta, 1 - cos theta) lives natively on the circle S^1. In one line of algebra, dH_theta/dt = -r_theta omega^2 <= 0 is guaranteed by construction: the model can never invent energy. Click 3: to avoid oscillatory local minima in trajectory shooting, we use a 2-stage curriculum (fast 1-step warm-start followed by gradient-clipped multiple shooting with L2 regularization on the nonlinear residual). Total size: just 68 parameters, 38 times smaller than both baselines, and it recovers the true physics g/l = 9.804 and c = 0.1005 directly from noisy data.
