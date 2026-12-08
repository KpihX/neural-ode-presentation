---
kind: build
status: final
steps: s16j_kin_1, s16j_kin_2, s16j_kin_3
caption: Our improvement (notebook 03d): same CNF and protocol as 03b, kinetic penalty weight lambda swept; after Finlay et al. (2020).
---

# Our Improvement: Kinetic Regularization as a Bolza Problem

> A running cost λ∫‖f‖² dt straightens the transport: fewer solver steps at the same likelihood.

## Notes

Click 1: our improvement uses the course's own tools. Training had a terminal cost only. Following Finlay and coauthors, we add a running cost, lambda times the integral of the squared speed of the particles. The problem becomes a Bolza problem, and its optimum is the transport that moves particles the least, the Benamou-Brenier view of optimal transport: straight, constant-speed paths, which an adaptive solver integrates in few steps. Click 2: that is what we measure: the solver ends training with 16 steps without the penalty, 11 with lambda equal to 0.05, and 8 with 0.2. Click 3: and the likelihood is unchanged at lambda equal to 0.05, 1.183 against 1.186, while the kinetic energy drops by two thirds and the paths straighten. A larger lambda costs likelihood, so lambda is a precision versus cost knob. To conclude Part II: continuous time turns a determinant into a trace, training is an optimal control problem solved with the Pontryagin costate, and a running cost makes that control cheaper to integrate.
