---
kind: columns
status: final
outcome: Responsibility is decided at modelling time
---

# Professor Matin's Five Questions, Applied

> Click through what is optimized, what is guaranteed, what is assumed, what is constrained, what it costs.

## Questions 1 and 2 {blue}

**What is optimized, and what is guaranteed?**
Loss and solver tolerance; existence and uniqueness via Lipschitz.

Who chose the loss? What does the adjoint guarantee? Unique flow and correct gradient, not global optimality.

## Questions 3 and 4 {amber}

**What is assumed, and what is enforced?**
Smooth vector field and reversible solve; almost nothing is enforced.

No runtime budget or NFE cap is imposed unless we monitor it. Well-posedness is a modelling choice.

## Question 5 {teal}

**What does it cost?**
Function evaluations, memory, and backward drift.

NFE rises with conditioning; memory is flat at 56 B; stiff reversal needs checkpoints; 1.50 s versus 36.20 s in Lab 2.

## Notes

Click one: the objective is not just the supervised loss, it also includes the numerical tolerance chosen by the practitioner, and nobody audits that choice by default. Click two: the assumptions are a smooth vector field and a reversible solve. The constraints are weak: we enforce neither an NFE budget nor a drift bound unless we explicitly monitor them. Click three: the cost is measured in function evaluations, in memory, and in reverse-time drift. Click four: the conclusion matches the course philosophy. Responsibility is decided at the modelling stage, long before the solver runs.
