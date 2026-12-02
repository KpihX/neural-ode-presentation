---
kind: columns
status: final
outcome: One Continuous Principle (dz/dt = f(z, t, θ)) Bridges All Three Gaps
---

# State of the Art, Discrete Gaps & Roadmap

> Discrete deep architectures hit three structural walls; Chen et al. (2018) unify all three in continuous time.

## Deep Networks · Part I {blue}

**SOTA:** ResNets stack hₜ₊₁ = hₜ + f(hₜ, θₜ).
**Gap:** O(L) memory, fixed Δt = 1, rigid depth.

**Part I (Ivann):** ODE-Net, Adjoint in O(1) RAM, Lab 2 & our pH-ODE.

## Generative Models · Part II {teal}

**SOTA:** Normalizing Flows compose bijections.
**Gap:** O(D³) Jacobian determinant bottleneck.

**Part II (Hamed):** Continuous Normalizing Flows, O(D) trace & FFJORD.

## Sequential Models · Part III {violet}

**SOTA:** RNNs / GRUs run on fixed ticks.
**Gap:** Fail on irregularly sampled data.

**Part III (Hamza):** Latent ODEs with RNN encoder & ODE decoder.

## Notes

Before diving into Part I, here is the state of the art, the three discrete gaps that motivate the entire paper, and our team roadmap. Click 1: in supervised deep learning, ResNets stack discrete residual blocks h_{t+1} = h_t + f(h_t). They hit an O(L) memory wall and freeze depth L in advance. Part I, my part, replaces those blocks by an ODE-Net trained with the adjoint method in O(1) memory, then benchmarks and improves it on Course Lab 2. Click 2: in generative modeling, discrete Normalizing Flows pay an O(D^3) Jacobian determinant cost. Part II, Hamed's part, moves to Continuous Normalizing Flows where the determinant simplifies to an O(D) trace. Click 3: in sequential modeling, RNNs assume a uniform time grid and struggle with irregular observations. Part III, Hamza's part, introduces Latent ODEs for arbitrary time stamps. Click 4: all three parts share one continuous principle, dz/dt = f(z, t, theta), which unifies the whole paper.
