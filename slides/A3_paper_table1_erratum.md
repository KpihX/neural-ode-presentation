---
kind: figure
status: final
annexe: true
figure: a03_table1_erratum
caption: Our independent JAX x64 verification of Algorithm 1: exact gradients (< 1e-11 vs AD) and O(1) memory.
---

# Annex A3 · Independent Verification of Algorithm 1 (JAX x64)

> Relative error 3.92e-12 vs RK4 AD, 4.79e-12 vs diffrax AD, 5.63e-10 vs finite differences; flat 56 B RAM.

## Notes

Backup slide for technical jury questions on our implementation. To verify our from-scratch implementation of Algorithm 1 in 64-bit JAX, we compared its parameter gradient against direct reverse-mode autodiff through RK4, direct autodiff through diffrax, and central finite differences. Relative errors are 3.92e-12, 4.79e-12, and 5.63e-10 respectively, confirming machine-precision exactness while retained activation memory stays flat at 56 bytes versus 65,536 bytes at L = 4096.
