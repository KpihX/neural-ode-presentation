---
kind: build
status: final
steps: s11_nfe_1, s11_nfe_2, s11_nfe_3
caption: Chen et al. (2018), Section 3 & Figure 3a-d (including v6 Fig. 3c erratum, Vanni et al. 2026).
---

# Paper Figure 3: Error Control, Speed Trade-off & Implicit Depth

> Tuning solver tolerance trades accuracy for speed; NFE acts as adaptive depth that grows during training.

## Notes

Click 1: Figure 3a and 3b of the paper show explicit error control. Tightening the solver tolerance directly reduces numerical error, and forward wall-clock time scales linearly with the number of function evaluations, NFE. This gives a practical lever impossible in a fixed ResNet: train at high precision, then relax tolerance at test time for fast or low-power inference. Click 2: Figure 3c compares backward versus forward NFE. Earlier versions of the paper reported a ratio near 0.5 due to a logging bug; the v6 correction following Vanni et al. (2026) fixes the median ratio to roughly 0.8 across tolerances 1e-5 to 1e-1, and our own JAX verification measures 0.91. Even corrected, the adjoint pass is not only O(1) in memory, it is slightly cheaper than backpropagating through every forward evaluation. Click 3: Figure 3d shows implicit depth: NFE increases naturally throughout training as the learned dynamics become more complex, adapting compute to the problem without fixing L in advance.
