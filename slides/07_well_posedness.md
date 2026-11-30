---
kind: build
status: final
steps: s07_wellposed_1, s07_wellposed_2, s07_wellposed_3
caption: sqrt of |x| is non-unique, x squared blows up at t = 1.0, and a relay is discontinuous.
---

# Lecture 1 Link: Picard-Lindelof and Three Failure Modes

> Lipschitz in the state gives existence, uniqueness, and an invertible flow.

## Notes

Click 1: Picard-Lindelof is not an abstract footnote here. If the learned vector field is Lipschitz in z, the flow exists, is unique, and defines a bijection between the initial and final states. That is exactly the condition for a reversible generative model. Click 2: our lecture gave three ways to break it. With sqrt of absolute x, two branches satisfy the same initial condition; our residual check is 0.0 on the zero branch and 0.0234 on the quadratic branch. With x squared, the solution blows up at t equals 1.0, and the numerical crossing appears at 1.08. With a relay, the right-hand side jumps, so the amplitude decays in discrete steps from 0.07 to 0.006. Click 3: the responsible fix is at modelling time. Enforce a Lipschitz bound through spectral normalization or gradient clipping, and the learned dynamics inherit well-posedness instead of hoping for it.
