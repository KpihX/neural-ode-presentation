---
kind: build
status: final
steps: s16b_det_1, s16b_det_2, s16b_det_3
caption: Measured in JAX (notebook 03c): log-determinant of a width-M planar layer versus the CNF trace, batch of 256 points.
---

# Normalizing Flows Hit a Determinant Wall

> Exact likelihood needs log|det ∂g/∂z| at every layer: O(D³) in general, so planar flows stack one-unit layers.

## Notes

Click 1: a normalizing flow pushes a Gaussian through an invertible map until it looks like the data, here two moons. The density is exact, through the change of variables: log p of x is log p0 of z0 minus the log-determinants of the layer Jacobians. That determinant measures how each layer stretches volume, and for a dense D by D Jacobian it costs order D cubed. Click 2: the classic workaround is the planar flow. Each layer pushes points along one direction, so the update is rank one and the determinant has a closed form. The price: one hidden unit per layer, so planar flows must be deep and narrow, and deep stacks are hard to train. Click 3: we measured it. At width 256, the log-determinant is more than a thousand times slower than the trace that the continuous flow will use.
