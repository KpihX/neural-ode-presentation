---
kind: columns
status: final
outcome: Depth = Time, Backprop = Pontryagin Costate
---

# One Paper, Three Parts, One Mathematical Spine

> Click through the three owned parts, then the result that ties them together.

## Part I · ODE-Net and Adjoint {blue}

**Ivann KAMDEM POUOKAM**
ResNet to ODE, costate bridge, verified gradients.

The continuous limit of a residual network, the adjoint as a costate, and an O(1) memory backward solve.

## Part II · Continuous Normalizing Flows {teal}

**Hamed Sare**
Liouville transport and FFJORD.

Instantaneous change of variables replaces a stack of discrete flows by a learned vector field.

## Part III · Latent ODEs {violet}

**Hamza Guelzim**
Irregular sampling and latent trajectories.

A recurrent encoder plus an ODE decoder handles observations that do not land on a regular grid.

## Notes

Here is the full arc. Click one: Part I is mine, and it is where the course's optimal-control bridge lives. Click two: Hamed takes continuous normalizing flows, where the log-density evolves by the instantaneous change of variables formula. Click three: Hamza takes latent ODEs, designed for irregularly sampled data. Click four: the common object is the flow of a learned vector field, and its gradient is computed by the same costate mathematics Professor Matin developed in the optimal-control lectures. We close with a single sentence that stays on screen through questions.
