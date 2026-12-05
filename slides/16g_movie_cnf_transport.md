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

This loop is our trained CNF in motion. On the left, three thousand Gaussian samples follow the learned ODE from time 0 to time 1, coloured by where they end up. On the right, the density at each intermediate time, computed exactly from Theorem 1 by integrating the trace backward from each grid point. The Gaussian first splits into two groups, then each group is bent into a moon, and the density sharpens into two thin arcs. No layer, no determinant: one vector field, integrated in time.
