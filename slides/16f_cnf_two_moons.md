---
kind: build
status: final
steps: s16f_moons_1, s16f_moons_2, s16f_moons_3
caption: Same protocol for both models (notebook 03b): 2,000 Adam steps, batch 512, seed 0; test NLL on 5,000 held-out points.
---

# Two Moons: CNF vs Discrete Planar Flow

> Same planar budget (64 units vs 64 layers): the CNF separates the moons and reaches a lower test NLL.

## Notes

Click 1: our main experiment reproduces Section 4.1 on two moons, trained by maximum likelihood. The baseline, a planar flow with 64 layers, captures the rough shape but blurs the moons. Click 2: the continuous flow, with 64 units in a single ODE, separates them cleanly, with a test negative log-likelihood of 1.19 against 1.42 nats. Caveat: the comparison is at equal planar budget, since the gate network adds parameters. Click 3: being invertible, the CNF also samples: Gaussian points split in two, then bend into the moons, as in Figure 5 of the paper.
