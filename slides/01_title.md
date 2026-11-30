---
kind: title
status: final
---

# Neural Ordinary Differential Equations: Continuous-Depth Learning Through Optimal Control

> From a ResNet as forward Euler to the Pontryagin costate: depth is time, backprop is an adjoint

## Credits {grey}

**Ivann KAMDEM POUOKAM · Hamed Sare · Hamza Guelzim**
CSC_51076_EP, Optimisation and Responsible AI, École polytechnique, December 9, 2026

## Notes

Welcome. We are Team 4, and this is our Part I contribution on Neural Ordinary Differential Equations, based on Chen, Rubanova, Bettencourt and Duvenaud, NeurIPS 2018. Our group splits the paper in three: I handle the ODE-Net and its adjoint, Hamed handles continuous normalizing flows, and Hamza handles latent ODEs. The one line we ask you to remember is the mandatory bridge of this course: training through an ODE solver with the adjoint method is exactly training with the Pontryagin costate of the dynamics. Everything in Part I is built to make that sentence visible, and every number we show is traced either to the paper or to our verified notebook outputs.
