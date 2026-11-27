"""High-level VQVAE model implementation."""
from typing import override

from torch import nn

from lgm.layers import EncoderDecoderConfig
from lgm.models.autoencoder import Autoencoder, Likelihood
from lgm.models.gan import Discriminator, GAN
from lgm.types import DataBatchFloat, DataBatchIndex
from .vq import VectorQuantizer


class VQVAE(Autoencoder):
    @override
    def __init__(self,
                 likelihood: Likelihood,
                 enc_dec_config: EncoderDecoderConfig,
                 quantizer: VectorQuantizer):
        """Vector-quantized autoencoder.

        Parameters:
            quantizer: Instance of `VectorQuantizer`.
            Remaining: See `lgm.models.autoencoder.Autoencoder`.
        """
        super().__init__(likelihood, enc_dec_config)
        self.quantizer = quantizer

    @override
    def forward(self,
                inputs: DataBatchFloat,
                map_to_expected: bool = False) -> DataBatchFloat:
        raise NotImplementedError("Implement the forward step! This should consist of encoder, "
            "quantizer and decoder. Also, we must take care to map the reconstructions back to the "
            "data space properly. This will depend on the likelihood. Check autoencoder/vae "
            "implementation on how this is usally done (map_to_expected)!")


    def enquantize(self,
                   inputs: DataBatchFloat) -> DataBatchIndex:
        """Encode and quantize incoming data to codebook indices (not vectors)."""
        return self.quantizer(self.encoder(inputs), return_indices=True)[1]


class VQGAN(GAN):
    @override
    def __init__(self,
                 vqvae: VQVAE,
                 discriminator: Discriminator | None):
        """Container module for VQGAN training.
        
        Do not try to call this as a module. It's just a place to bundle vqvae and discriminator
        parameters. NOTE that if you want to train without a GAN loss, our interface is a bit lazy
        in that you will still have to pass something as a discriminator. However, you may well get
        away with simply passing `None` in that case.
        """
        # cursed... but I don't want to call GAN.__init__.
        # the inheritance from GAN is only due to the mess of generic types I have made.
        nn.Module.__init__(self)
        self.vqvae = vqvae
        self.discriminator = discriminator
