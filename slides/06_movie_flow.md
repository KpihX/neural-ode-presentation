---
kind: movie
status: final
movie: anim_resnet_to_flow
formula: h(k+1) = h(k) + f(h(k),theta_k)  ->  dz/dt = f(z,t,theta)
caption: Discrete Euler jumps morph into a smooth continuous flow. The movie loops automatically.
---

# A Stack of Blocks Melts Into a Flow

> Watch the staircase become a single vector field as the step size goes to zero.

## Notes

This is the same idea as a live animation. On the left, the coral dots are the residual layers, separated by jumps of size one. As the loop progresses, the staircase interpolates into a smooth trajectory and the dots fade away. On the right, the arrows are the learned vector field f of z and t. Nothing about the parameters changed; only the way we integrate them did. This is why an ODE-Net can be thought of as a network with infinitely many weight-sharing layers and an adaptively chosen depth.
