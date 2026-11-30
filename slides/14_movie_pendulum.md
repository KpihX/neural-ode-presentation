---
kind: movie
status: final
movie: anim_pendulum_rollout
formula: θ̈ + 0.1θ̇ + 9.81 sin θ = 0, Δt = 0.05 s  |  1x RMSE: 0.334 discrete vs 0.420 continuous
caption: Ground truth, discrete NN, and continuous Neural ODE rollouts with the phase portrait.
---

# Same Pendulum, Three Trajectories

> The cursor sweeps through the rollout; the phase portrait shows where each model drifts.

## Notes

The dark line is the ground truth generated with the course's pendulum physics. The blue line is the discrete one-step network from Lab 2, and the coral line is the continuous neural ODE. On the right, the phase portrait shows the same three trajectories in angle and angular velocity. The honest reading is that the blue line hugs the truth slightly better on this uniform grid, while the coral line pays many solver evaluations to follow the same dynamics. This movie is the visual version of the previous slide's numbers, and it loops so you can watch the drift accumulate.
