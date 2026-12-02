---
kind: build
status: final
steps: s13_pendulum_1, s13_pendulum_2, s13_pendulum_3
caption: Verified JAX x64 3-way benchmark: Lab 2 Discrete NN < Chen et al. Neural ODE < Our pH-ODE across every horizon, OOD, and energy.
---

# 3-Way Verified Results: Lab 2 vs Chen et al. vs Our pH-ODE

> Our 68-parameter pH-ODE beats Chen et al. by 11x at 4x horizon, 76x OOD, and cuts energy drift by 2,688x.

## Notes

Click 1: here is the full 3-way rollout comparison on a log scale across 1x (5 s), 2x (10 s), 4x (20 s), and out-of-distribution large swings. Watch the three-tier progression: Lab 2's discrete network degrades from 0.119 to 0.280 and 0.633 OOD; Chen et al.'s vanilla Neural ODE improves in-distribution to 0.044-0.087 but still breaks OOD at 0.606; our Dissipative Port-Hamiltonian Neural ODE stays below 0.008 across all horizons AND out-of-distribution (0.0080, a 76x gain OOD). Click 2: the complete scorecard confirms the gain on every metric: 68 parameters instead of 2,594 (38x smaller), 14.6 s training instead of 33.2 s (2.3x faster than Chen et al.), lower NFE (300 vs 312), and forbidden energy drift collapsed from 0.672 down to 0.00025 (2,688x lower). Click 3: the takeaway aligns directly with the course's thesis: structuring the continuous dynamics at modelling time turns Neural ODEs from a black-box curiosity into a physically trustworthy, sample-efficient simulator.
