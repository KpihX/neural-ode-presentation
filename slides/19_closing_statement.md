---
kind: statement
status: final
---

# Depth is time, and backpropagation is the Pontryagin costate of a learned flow.

> One augmented backward ODE gives exact gradients in O(1) memory; this slide stays up through questions.

## Notes

This is the sentence we want you to leave with. A neural network with many residual layers is a discretized dynamical system. Let the step size go to zero and depth becomes time. Differentiate that system the way optimal control does, with a costate integrated backwards, and backpropagation becomes the Pontryagin adjoint in one augmented ODE with constant memory. Full derivations and every measured number are in the annexes. We are ready for your questions with this slide still on screen.
