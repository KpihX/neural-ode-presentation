---
kind: section
status: final
number: I
---

# From Discrete Layers to Continuous Flows

> Part I: ODE-NET, the adjoint bridge, and an honest numerical audit

## Notes

Part I has four moves. First we show the memory and discretization problem with a plain residual stack. Second we let the step size go to zero and obtain a neural ODE. Third we derive the gradient the way optimal control does, through a costate. Fourth we check the claim against our own JAX experiments, including the cases where the continuous model does not win.
