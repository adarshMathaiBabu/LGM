"""This module implements a lightning module for training a "VQGAN"."""
from collections.abc import Callable
from typing import Literal, override

import torch
from torch import nn

from lgm.models.autoencoder.training import AETrainingModuleBase
from lgm.models.gan.training import GANTrainingModuleParallel
from lgm.ops import sum_except
from lgm.optimizers import OptimizationConfig
from lgm.types import DataBatchFloat, LabelBatch, ScalarFloat
from lgm.utils import rescale_likelihood
from .model import VQGAN


class VQGANTrainingModule(AETrainingModuleBase[VQGAN], GANTrainingModuleParallel):
    """Lightning module for training a VQVAE.
    
    While there is a "variational" in the name, VQVAE training is quite different from standard
    VAEs. We still have a reconstruction loss, but the model is constructed in a way that the
    KL-divergence becomes constant, so it drops out of the loss (as the gradient is 0 anyway). In
    case you are interested, since the posterior is "one-hot" with a probability of 1 for the
    minimum-distance codebook entry, and the prior is chosen uniformly, the KL-divergence is always
    `log(K)`, where `K` is the number of codebook vectors.  
    In addition, there is a "commitment loss", bringing encoder outputs closer to their "chosen"
    codebook entries. This prevents them from escaping arbitrarily far, and is important to combat
    issues that can arise due to the quantization error between actual encoder outputs and codebook
    entries, which is "lost" by the straight-through estimator.

    Crucially, we optionally add a GAN discriminator as additional signal for the autoencoder. This
    is why in the code below, we sometimes refer to "g" in variable names etc -- we actually mean
    the autoencoder by that!
    """
    @override
    def __init__(self,
                 model: VQGAN,
                 optimization_config: OptimizationConfig,
                 scale_multiplier: float = 256.,
                 reconstruction_loss_fn: Callable[[DataBatchFloat,
                                                   DataBatchFloat],
                                                   ScalarFloat] | None = None,
                 beta: float = 1.,
                 gan_loss_scale: float = 0.,
                 feature_matching: float = 0.):
        """Configure the module.

        Note that we leave out some of the GAN arguments to keep things simple. We force `MSELoss`,
        i.e. LSGAN, and thus also have no use for label smoothing.

        Parameters:
            model: `VQGAN` instance.
            beta: Multiplier for commitment loss.
            gan_loss_scale: Multiplier for GAN loss.
            feature_matching: Multiplier for feature matching in GAN loss. Note that this is only
                the relative scaling to the classification loss, and the overall GAN loss is yet
                again scaled by the `gan_loss_scale` argument.
            Remaining: See `lgm.models.autoencoder.Autoencoder`.
        """
        GANTrainingModuleParallel.__init__(self,
                                           model=model,
                                           optimization_config=optimization_config,
                                           d_loss_fn=nn.MSELoss(),
                                           feature_matching=feature_matching)
        self.beta = beta
        self.gan_loss_scale = gan_loss_scale

        # unfortunately we cannot use AETrainer.__init__ due to multiple inheritance shenanigangs
        if reconstruction_loss_fn is None:
            reconstruction_loss_fn = self.model.vqvae.likelihood.loss
        self.reconstruction_loss_fn = reconstruction_loss_fn

        self.scale_multiplier = scale_multiplier

    @override
    def training_step(self,
                      batch: tuple[DataBatchFloat, LabelBatch],
                      batch_index: int):
        d_loss, g_loss = self.core_step("train", batch, batch_index)

        optimizer = self.optimizers()
        scheduler = self.lr_schedulers()
        optimizer.zero_grad()
        if self.gan_loss_scale > 0.:
            self.manual_backward(d_loss,
                                 inputs=list(self.model.discriminator.parameters()),
                                 retain_graph=True)
        self.manual_backward(g_loss, inputs=list(self.model.vqvae.parameters()))
        optimizer.step()
        scheduler.step()

    @override
    def core_step(self,
                  tag: Literal["train", "val", "test"],
                  batch: tuple[DataBatchFloat, LabelBatch],
                  batch_index: int) -> tuple[ScalarFloat, ScalarFloat]:
        """Compute reconstructions and corresponding loss, as well as commitment loss.

        Parameters:
            See: `TrainingModuleBase`.

        Returns:
            Tuple of discriminator and "generator" (i.e. VQVAE) losses. The latter is the sum of
            "everything": Reconstruction, commitment, GAN classificaton loss, feature matching.
        """
        input_batch, _ = batch
        output_batch, reconstruction_loss, commitment_loss = self.core_step_vqvae(input_batch)

        # No codebook loss: the codebook is updated by the quantizer's moving average.
        vae_loss = reconstruction_loss + self.beta * commitment_loss
        gan_metrics, d_loss, g_loss = self.core_step_gan(input_batch, output_batch)
        total_g_loss = vae_loss + self.gan_loss_scale * g_loss

        # the below just for show :) the loss above is sufficient for training!
        with torch.inference_mode():
            nll = self.model.vqvae.likelihood.nll(output_batch, input_batch)
            nll = rescale_likelihood(nll,
                                     input_batch,
                                     self.scale_multiplier,
                                     self.trainer.datamodule.normalizer.log_inverse_jacobian)

        vq_metrics = {"reconstruction_loss": reconstruction_loss,
                      "commitment_loss": commitment_loss,
                      "vqvae_loss": vae_loss,
                      "negative_log_likelihood": nll}
        self.log_metrics(tag, (gan_metrics | vq_metrics) if self.gan_loss_scale > 0 else vq_metrics)
        return d_loss, total_g_loss

    def core_step_vqvae(self,
                        input_batch: DataBatchFloat) -> tuple[DataBatchFloat, ScalarFloat, ScalarFloat]:
        """Takes care of the VQVAE part of the core step.
        
        Parameters:
            input_batch: Batch of real data to reconstruct.

        Returns:
            Tuple of reconstructions, reconstruction loss, commitment loss. We need the outputs to
            give them to the GAN part of the step.
        """
        encodings = self.model.vqvae.encoder(input_batch)
        quantized = self.model.vqvae.quantizer(encodings)
        output_batch = self.model.vqvae.decoder(quantized)

        reconstruction_loss = self.reconstruction_loss_fn(output_batch, input_batch)
        commitment_loss = self.commitment_loss(encodings, quantized)

        return output_batch, reconstruction_loss, commitment_loss

    def commitment_loss(self,
                        encodings: DataBatchFloat,
                        quantized: DataBatchFloat) -> ScalarFloat:
        """Prevents encoder outputs from "escaping" arbitrarily far.
        
        This is especially important to alleviate issues caused by inaccurate gradients due to
        quantization.
        """
        # Detach quantized vectors so gradients update the encoder only, not the codebook.
        # Sum over every axis except the batch, then average over the batch, matching the
        # reconstruction loss. A mean over all dimensions would require a much larger beta.
        return sum_except((encodings - quantized.detach()) ** 2).mean()

    def core_step_gan(self,
                      input_batch: DataBatchFloat,
                      reconstruction_batch: DataBatchFloat) -> tuple[dict[str, ScalarFloat], ScalarFloat, ScalarFloat]:
        """Core step for the GAN part."""
        if self.gan_loss_scale > 0.:
            generated_batch = self.model.vqvae.expected_value(reconstruction_batch)
            return self.core_step_generic(input_batch, generated_batch)
        else:
            return ({"discriminator_loss": torch.tensor(0.),
                     "generator_loss": torch.tensor(0.),
                     "feature_matching_loss": torch.tensor(0.)},
                    torch.tensor(0.),
                    torch.tensor(0.))

    @override
    def forward(self,
                inputs: DataBatchFloat,
                map_to_expected: bool = False) -> DataBatchFloat:
        """Forward method with additional expected value toggle. See `Autoencoder.forward()`."""
        return self.model.vqvae(inputs, map_to_expected=map_to_expected)

    @override
    def generate(self,
                 n_samples: int) -> DataBatchFloat:
        raise NotImplementedError("VQVAE on its own cannot generate!")
