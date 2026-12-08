---
kind: build
status: final
steps: s16h_width_1, s16h_width_2, s16h_width_3
caption: Our ablation (notebook 03c): 8 models, budget = K layers for the planar flow or M units for the CNF, one seed (cf. paper Fig. 4d).
---

# Width vs Depth: Spending the Same Planar Budget

> At every budget the CNF reaches a lower test NLL, but its training time grows with the solver work.

## Notes

Click 1: is the gain luck at one size? We trained both models at budgets 2, 8, 32 and 64. The planar flow improves up to 32 layers, then degrades at 64: deep planar flows are hard to optimize. Click 2: the continuous flow spends the budget in width, inside one ODE, and is lower at every budget, with the largest gap at 8. This supports the paper's argument: width is easier to train than depth. One seed only. Click 3: the price is time: a few seconds for the planar flow, up to a hundred seconds for the CNF, because every step solves two ODEs, forward and adjoint, whose difficulty grows with the learned dynamics.
