---
kind: build
status: final
steps: s16i_cost_1, s16i_cost_2, s16i_cost_3
caption: Solver steps from our training log; tolerance sweep on the trained CNF (reference 1e-10); Hutchinson check from notebook 03a. FFJORD: Grathwohl et al. (2019).
---

# The Price of Continuity: Solver Cost and Limits

> Solver steps grow during training; the tolerance trades precision for speed; the cheap trace has a limit.

## Notes

Click 1: continuity is not free. The adaptive solver chooses its number of steps, and as the dynamics get more complex it grows from 3 to 16 during training, as in Figure 3d: the solver chooses the depth. Click 2: the upside is a precision knob: at test time, loosening the tolerance from 1e-8 to 1e-3 cuts the steps by ten for a few thousandths of a nat. Click 3: two limits. The exact trace is cheap only because planar units are rank one; a free-form network needs Hutchinson's estimator, as in FFJORD, which we checked in 128 dimensions. And the CNF trains much slower, with 1,120 extra gate parameters. The first limit, the solver cost, is the one we tackle next.
