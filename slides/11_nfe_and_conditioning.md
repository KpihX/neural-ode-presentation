---
kind: build
status: final
steps: s11_nfe_1, s11_nfe_2, s11_nfe_3
caption: Course Lab 2 damped pendulum (g/l = 9.81, c = 0.1, Δt = 0.05 s, σ = 0.02): Chen et al. beats Lab 2 by 3.2x, yet violates energy & OOD.
---

# Concrete Lab 2 Case: Discrete NN vs Chen et al. Neural ODE

> On noisy pendulum trajectories, continuous ODE shooting beats Lab 2 by 3.2x, but exposes two structural flaws.

## Notes

Click 1: we take the course's concrete deep-learning dynamics benchmark from Lab 2: a damped pendulum with g/l = 9.81, damping c = 0.1, sampled at dt = 0.05 s with realistic sensor noise sigma = 0.02. Lab 2 trains a 2,594-parameter discrete one-step Euler network on finite differences (x_{k+1} - x_k)/dt, which amplifies sensor noise by 1/dt = 20x. Click 2: replacing that discrete model by Chen et al.'s continuous Neural ODE (same 2,594 parameters, integrated with Tsit5 on multi-step windows) cuts rollout RMSE by 2.7x to 3.2x across 1x, 2x, and 4x horizons (0.087 vs 0.280 at 20 s). Click 3: however, our audit reveals two major limitations of the vanilla Neural ODE: first, an unconstrained MLP violates energy dissipation, accumulating 0.672 J of forbidden energy creation at 4x (2.5x worse than Lab 2); second, it still fails out-of-distribution on large swings (RMSE 0.606) and takes 33 s to train. This motivates our optimization next.
