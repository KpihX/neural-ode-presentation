---
kind: section
status: final
number: II
---

# Continuous Normalizing Flows

> Part II: the instantaneous change of variables, transport as optimal control, and a two-moons audit

## Notes

Part II applies the same continuous-depth idea to generative modelling, Section 4 of the paper. Four moves again. First, the determinant wall that limits discrete normalizing flows. Second, Theorem 1, which turns that determinant into a trace. Third, the course bridge: training a flow is an optimal control problem whose adjoint is the Pontryagin costate. Fourth, our own JAX experiments on two moons, a width-versus-depth study, and what continuity costs.
