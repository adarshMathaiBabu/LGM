"""This module implements a vector-quantized autoencoder with optional GAN loss.

The codebook is learned through exponential moving average and can be optionally initialized with
k-means. We use straight-through estimation for learning, i.e. no Gumbel-Softmax tricks.

We also provide code for residual vector quantization, a technique that employs multiple codebooks
to massively improve bandwidth. For example, two codebooks with 1000 entries each are (roughly)
equivalent to a single codebook with 1,000,000 entries.

Finally, we optionally train a GAN discriminator, and have the decoder double as a kind of
generator. Training on a GAN loss in addition to the standard reconstruction loss often results in
significantly higher-quality reconstructions. This technique is not exclusive to VQ-VAEs; it can be
employed with regular (variational) autoencoders, as well.

REFERENCES
VQVAE: https://arxiv.org/abs/1711.00937
VQGAN: https://arxiv.org/abs/2012.09841
L1 loss + PatchGAN combo: https://arxiv.org/abs/1611.07004
Residual VQ: https://ieeexplore.ieee.org/document/9625818
"""
from .model import VQVAE, VQGAN
from .residual import ResidualVQ
from .training import VQGANTrainingModule
from .vq import VectorQuantizer
