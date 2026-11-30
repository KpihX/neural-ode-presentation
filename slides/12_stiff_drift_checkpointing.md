---
kind: build
status: final
steps: s12_drift_1, s12_drift_2, s12_drift_3
caption: Lab 3 shooting sensitivity ratio 15.17x: conditioning, not memory, is the real cost.
---

# Numerical Honesty: Reverse-Time Drift on Stiff ODEs

> Reconstruction error is 1.86e-10 smooth, 1.68e-4 stiff, and 4.24e-10 with 8 checkpoints.

## Notes

Click 1: reversing a stiff ODE in time is harder than reversing a smooth one. Our backward reconstruction error is 1.86e-10 on a smooth problem but 1.68e-4 on the stiff one, four orders of magnitude worse. Hiding that would be dishonest. Click 2: checkpointing fixes it. Storing a single checkpoint leaves the stiff error at 1.68e-4; eight checkpoints bring it back to 4.24e-10. The memory is still small, but it is no longer strictly constant. We should say O(1) up to the checkpoints we choose. Click 3: Lab 3 gives the discrete analogue. Single shooting had to store 200 states and a sensitivity Jacobian spanning a 15.17x ratio, while the adjoint formulation needs only 7 stored states. The adjoint is cleaner, but both are fighting the same conditioning problem.
