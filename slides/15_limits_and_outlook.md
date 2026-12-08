---
kind: build
status: final
steps: s15_limits_1, s15_limits_2
caption: Critical scope of Part I: architectural limits of fixed-θ ODE-Nets and open hypothesis toward continuous weight ODEs θ(t).
---

# Limits & Open Outlook: Beyond Shared Static Weights

> pH-ODE fixes physical systems, not general ODE-Nets: how do we scale continuous depth like RegNet?

## Notes

Click 1: let us be scientifically honest about our Part I optimization. Our Dissipative pH-ODE is a domain-specific improvement for physical systems such as the pendulum, not a general architectural fix for all ODE-Nets. Standard ODE-Nets still carry a structural limit compared to mature deep networks like ResNet or RegNet: the state dimension d stays fixed inside ODESolve and every continuous layer shares the same static weights theta, whereas RegNet obeys explicit width and weight scaling laws across stages. Click 2: this motivates a natural mathematical hypothesis as an open outlook. Instead of freezing theta, what if the weights themselves evolve in continuous time according to a second differential equation d theta / dt = g(theta, t, phi), coupled to dz / dt = f(z, theta(t), t), where the operator g remains to be designed or learned?

