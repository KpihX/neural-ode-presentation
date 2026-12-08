---
kind: movie
status: final
movie: anim_cnf_transport
formula: Left: particles z(t) of the trained CNF  |  Right: their density p_t from ∂log p/∂t = −tr(∂f/∂z)
caption: Recomputed from the trained parameters of notebook 03b: 3,000 forward samples and the density p_t on a 90 x 90 grid, t from 0 to 1.
---

# Watching Noise Become Data

> The Gaussian splits into two groups, then bends into two moons, while the density sharpens along the way.

## Notes

Here is the trained flow in motion. On the left, samples follow the learned ODE; on the right, the density at each time, computed exactly with Theorem 1. Watch the Gaussian split into two groups, then each group bend into a moon, while the density sharpens into two thin arcs. No layer, no determinant: one vector field, integrated in time.
