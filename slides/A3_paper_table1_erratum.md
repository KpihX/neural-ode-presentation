---
kind: figure
status: final
annexe: true
chrome: true
figure: a03_table1_erratum
caption: MNIST performance transcribed from Table 1 of the paper, and the v6 Figure 3c correction.
---

# Annex A3 · Paper Table 1 and the v6 NFE Correction

> The paper's own comparison, plus our measured backward/forward evaluation ratio.

## Notes

Backup on the paper's evidence. Table 1 reports that the ODE-Net reaches 0.42 percent test error with 0.22 million parameters and constant memory, close to the ResNet at 0.41 percent with 0.60 million parameters but linear memory. The v6 correction concerns Figure 3c: the paper states a backward/forward NFE ratio of about 0.8, while our verified JAX x64 run measured 0.91 from 62 backward and 68 forward evaluations. We cite both, and we use our own measurement in the talk.
