---
kind: build
status: final
steps: s13_pendulum_1, s13_pendulum_2, s13_pendulum_3
caption: Discrete wins 1x/2x/4x RMSE and costs 1.50 s versus 36.20 s; neither gains an OOD advantage.
---

# Lab 2 Application: Damped Pendulum, an Honest Head-to-Head

> g/l = 9.81, c = 0.1, Δt = 0.05 s, and 4,546 parameters in each model.

## Notes

Click 1: we retrained the Lab 2 pendulum data two ways, with the same parameter count of 4546. The physics is fixed: g over l equals 9.81, damping c equals 0.1, and the training grid step is 0.05. Click 2: the head-to-head is not a victory for the neural ODE. The discrete model has lower rollout RMSE at 1x, 2x and 4x the training horizon, and the out-of-distribution error is also slightly lower for the discrete model. Click 3: the cost gap is large. The discrete model takes 1.50 seconds while the continuous one takes 36.20 seconds and needs 375 function evaluations, rising to 733 and 1363 at longer horizons. Energy drift is small in both, with the continuous model actually drifting more. The reason is simple: when the data live on a uniform grid and the horizon is short, a one-step map fitted on that grid is the better tool. Neural ODEs earn their keep when sampling is irregular or depth must adapt, not here.
