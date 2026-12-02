---
kind: build
status: final
steps: s10_gradient_1, s10_gradient_2, s10_gradient_3
caption: Chen et al. (2018), Section 3 & Table 1 (MNIST). L = discrete layers; L̃ = solver NFE (implicit depth).
---

# Paper Section 3: Replacing ResNets with ODEs on MNIST

> Six residual blocks replaced by one ODESolve module: same accuracy, 2.7x fewer parameters, O(1) memory.

## Notes

Click 1: in Section 3, Chen et al. test supervised learning on MNIST. Their baseline ResNet downsamples the image twice and applies 6 standard residual blocks, totalling 0.60 million parameters. In RK-Net and ODE-Net, those 6 residual blocks are replaced by a single ODESolve module with only 0.22 million parameters, nearly three times fewer. Here L is the number of discrete layers, and L tilde is the number of function evaluations requested by the ODE solver, acting as an implicit depth. Click 2: Table 1 shows the results. The 1-Layer MLP reaches 1.60 percent test error. ResNet reaches 0.41 percent with O(L) memory. RK-Net, which backpropagates directly through a Runge-Kutta solver, reaches 0.47 percent but still pays O(L tilde) memory. ODE-Net, trained with the adjoint sensitivity method, reaches 0.42 percent with O(1) memory. Click 3: the takeaway is clean: ODE-Net matches ResNet accuracy with 2.7 times fewer parameters and constant memory, and unlike RK-Net it works with implicit solvers such as Adams (LSODE/VODE) where direct backpropagation is impractical.
