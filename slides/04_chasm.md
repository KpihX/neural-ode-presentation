---
kind: build
status: final
steps: s04_chasm_1, s04_chasm_2, s04_chasm_3
caption: Retained memory from the verified lab outputs: O(L) for backprop, flat 56 B for the adjoint.
---

# The Deep Learning Memory and Discretization Chasm

> L residual blocks store L activation tensors and commit to a fixed step dt = 1.

## Notes

Click 1: a residual network is a chain of L transformations, h(k+1) = h(k) + f(h(k)). Each block is a forward Euler step with step size exactly one. There is no notion of adaptive compute here: the depth is chosen before training and never changes. Click 2: backpropagation must keep every activation to differentiate later, so retained memory grows linearly with L. Our verified measurement reaches 65,536 bytes at L equals 4096, with an O(L) wall. Click 3: the adjoint method breaks that wall. It retains a constant 56 bytes regardless of depth, a factor of 1170 at L equals 4096. The chasm is not a software detail; it is the difference between discretizing a network and differentiating a continuous flow.
