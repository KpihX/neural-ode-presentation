---
kind: build
status: final
steps: s16b_det_1, s16b_det_2, s16b_det_3
caption: Measured in JAX (notebook 03c): log-determinant of a width-M planar layer versus the CNF trace, batch of 256 points.
---

# Normalizing Flows Hit a Determinant Wall

> Exact likelihood needs log|det ∂g/∂z| at every layer: O(D³) in general, so planar flows stack one-unit layers.

## Notes

Click 1: a normalizing flow pushes a simple Gaussian through an invertible map g until it looks like the data, here two moons. Its strength is an exact density, through the change of variables: log p of x equals log p0 of z0 minus the sum of the log-determinants of each layer's Jacobian. The determinant measures how much each layer stretches volume, and for a dense D by D Jacobian it costs order D cubed. Click 2: the standard workaround is the planar flow of Rezende and Mohamed. Each layer pushes points along one direction u, depending on their side of a hyperplane. The update is rank one, so the determinant has a closed form, but only with one hidden unit per layer: a layer of width M would cost order M cubed again, so planar flows are forced to be deep and narrow. Click 3: we measured it. At width 256 the log-determinant is more than a thousand times slower than the trace formula the continuous flow will use. That is the wall Section 4 removes.
