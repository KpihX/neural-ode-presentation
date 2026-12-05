---
kind: build
status: final
steps: s16f_moons_1, s16f_moons_2, s16f_moons_3
caption: Same protocol for both models (notebook 03b): 2,000 Adam steps, batch 512, seed 0; test NLL on 5,000 held-out points.
---

# Two Moons: CNF vs Discrete Planar Flow

> Same planar budget (64 units vs 64 layers): the CNF separates the moons and reaches a lower test NLL.

## Notes

Click 1: our main experiment reproduces Section 4.1 on two moons, trained by maximum likelihood. The discrete baseline is a planar flow with 64 one-unit layers. Its density captures the rough S shape but blurs the moons and leaves mass between them. Click 2: the continuous flow, with 64 gated planar units in a single ODE, separates the two moons cleanly, and its test negative log-likelihood is clearly lower, 1.19 against 1.42 nats in our run. One caveat we come back to: the gate network adds parameters, so the comparison is at equal planar budget, not equal total size. Click 3: because the CNF is invertible by construction, we can also run it forward to sample. Along the bottom, Gaussian samples are transported from t = 0 to t = 1, coloured by their final position: the flow first splits the Gaussian in two, then bends each half into a moon, as in Figure 5 of the paper.
