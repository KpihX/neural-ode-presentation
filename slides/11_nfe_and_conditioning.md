---
kind: build
status: final
steps: s11_nfe_1, s11_nfe_2, s11_nfe_3
caption: 2D classification: 85 versus 331 parameters, NFE 3 to 23; v6 erratum backward/forward NFE = 0.91.
---

# Lab 1 Link: Solver Tolerance, Conditioning, and Compute

> Tsit5 goes from 8 to 81 steps as tolerance tightens, and error falls from 2.04e-2 to 1.97e-9.

## Notes

Click 1: tolerances are the step-size rules of Lab 1 applied to an ODE. At rtol and atol of 1e-3 the solver takes 8 steps and the error is 2.04e-2. At 1e-9 it takes 81 steps and the error is 1.97e-9. Accuracy is bought with function evaluations, not with parameters. Click 2: on our 2D classification task the ODE-Net uses 85 parameters where the ResNet uses 331, and the number of function evaluations climbs from 3 early in training to 23 later. Rising NFE is a conditioning story, exactly the kappa language of Lab 1. Click 3: be honest about the paper's correction. The v6 text reports a backward/forward NFE ratio of about 0.8 in Figure 3c, while our verified measurement is 0.91, from 62 backward and 68 forward evaluations. Both say the adjoint solve is not more expensive; we simply report our own number.
