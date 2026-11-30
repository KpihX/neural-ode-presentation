# Sources and traceability

## Primary paper

Ricky T. Q. Chen, Yulia Rubanova, Jesse Bettencourt, David Duvenaud,
"Neural Ordinary Differential Equations", NeurIPS 2018, arXiv:1806.07366 v6.
Local copy: `refs/chen2018_neural_ode.pdf`; authoritative copy in the parent
repository at `../refs/chen2018_neural_ode.pdf`.

Used for: Table 1 (MNIST test error, parameter counts, memory and time), the
adjoint equations, Algorithm 1, and the v6 Figure 3c note about the backward
and forward NFE ratio.

## Verified numerical outputs

`../nbs/figures_out/metrics.json`, produced by the team's notebooks:

- `notebook_00`: ResNet and Euler equivalence, convergence orders, solver
  tolerances and steps, and the three Picard failure modes.
- `notebook_01`: gradient checks in JAX x64, retained memory, classification
  parameter counts and NFE, and backward drift on stiff dynamics.
- `notebook_02`: damped pendulum physics, rollout RMSE, cost, energy drift, and
  the Lab 3 shooting sensitivity ratio.

These files are read at build time, so a slide can never drift from the source.

## Course bridge

Pontryagin et al., "The Mathematical Theory of Optimal Processes" (1962), as
framed in the CSC_51076_EP optimal control lectures: the adjoint equation is the
costate equation and the adjoint state is the gradient of the value. Vanni et
al. (2026) is cited in the discovery report for the Figure 3c correction.

## Code and fonts

Official implementations consulted in the parent repository: `torchdiffeq`,
`ffjord` and `diffrax`. Deck fonts: Maven Pro and Roboto, copied from the
k-presentation assets and shipped in `fonts/`. No external image assets are
used; every illustration is generated from the verified numbers.
