"""This module implements two examples of "coupling flows": NICE and Glow.

NICE is the first (known) Flow model, and is based purely on simple "shift" layers with a diagonal
scaling at the end. This model is rather restricted and might just end up being the worst-performing
model we see in this class. We heavily recommend a `Logit` transform as normalization for the
dataset; this leads to at least satisfactory performance on simple datasets like MNIST.

After NICE came RealNVP, which we skip here. RealNVP turned the "shift" layers into more general
affine layers, which can also provide scaling. They also came up with schemes to reshape and split
the data to accommodate convolutional networks, whereas NICE was purely based on MLPs. Another
important component were explicit normalization layers *as part of the coupling* (so not (just)
inside the transformation networks), without which training usually diverges.

Glow then replaced the fixed splitting of data into two parts by a learnable "rotation-like"
invertible convolution. This gives the model much more flexibility as to which parts of the input
should be transformed in each coupling layer. They also simplify a few choices made in RealNVP,
which is why we go straight to this model.

REFERENCES
NICE: https://arxiv.org/abs/1410.8516
RealNVP: https://arxiv.org/abs/1605.08803
Glow: https://arxiv.org/abs/1807.03039
"""
from .fun import corrupt_likelihoods, interpolate_partial
from .model import Bounded, Exp, GlowFlow, NiceFlow, Softplus
from .training import FlowTrainingModule
