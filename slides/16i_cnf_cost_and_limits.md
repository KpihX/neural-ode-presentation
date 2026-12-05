---
kind: build
status: final
steps: s16i_cost_1, s16i_cost_2, s16i_cost_3
caption: Solver steps from our training log; tolerance sweep on the trained CNF (reference 1e-10); Hutchinson check from notebook 03a. FFJORD: Grathwohl et al. (2019).
---

# The Price of Continuity: Solver Cost and Limits

> Solver steps grow during training; the tolerance trades precision for speed; the cheap trace has a limit.

## Notes

Click 1: continuity is not free. The adaptive solver decides how many steps it needs, about six evaluations of f each, and as the learned dynamics get more complex that number grows from 3 to 16 steps during training, as in Figure 3d of the paper: it is the continuous analogue of depth, chosen by the solver. Click 2: the upside is a precision knob. At test time, loosening the tolerance from 1e-8 to 1e-3 cuts the solver steps by about ten while changing the log-likelihood by a few thousandths of a nat. Click 3: two honest limits. First, the exact trace is cheap here only because planar units are rank one; a free-form network needs one pass per dimension, which is why FFJORD uses Hutchinson's estimator, unbiased with exactly the variance we predicted in 128 dimensions. Second, the CNF trains much slower than the planar flow, and its gate network adds 1,120 parameters, so a fair follow-up compares at equal total size. To sum up Part II: continuous time turns a determinant into a trace, and training the flow is an optimal control problem solved with the Pontryagin costate.
