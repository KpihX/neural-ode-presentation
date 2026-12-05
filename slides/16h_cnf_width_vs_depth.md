---
kind: build
status: final
steps: s16h_width_1, s16h_width_2, s16h_width_3
caption: Our ablation (notebook 03c): 8 models, budget = K layers for the planar flow or M units for the CNF, one seed (cf. paper Fig. 4d).
---

# Width vs Depth: Spending the Same Planar Budget

> At every budget the CNF reaches a lower test NLL, but its training time grows with the solver work.

## Notes

Click 1: is the gain luck at one size? We trained both models at four budgets: 2, 8, 32 and 64. For the discrete flow the budget is the number of one-unit layers. Its likelihood improves up to 32 layers and then degrades at 64: deep planar flows are hard to optimize in the same training budget. Click 2: the continuous flow spends the budget in width, inside one ODE, and is lower at every budget, with the largest gap at budget 8. This matches the paper's argument around Figure 4: a CNF adds capacity in width, which is easier to train than depth. One seed only, so the small gap at budget 2 is not significant. Click 3: the price is time. With the same 2,000 steps, the planar flow trains in a few seconds while the CNF needs from seconds to about a hundred seconds, because every step solves two ODEs whose difficulty grows with the learned dynamics.
