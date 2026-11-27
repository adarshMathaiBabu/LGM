"""Vector Quantizer implementation to be used in VQVAEs."""
from typing import override

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from torch import nn

from lgm.ops import channels_first_to_last, channels_last_to_first, squared_distances
from lgm.types import (DataBatchFloat, DataBatchFloatChannelsLast, DataBatchIndex, ScalarBool,
                       ScalarFloat, TabularBatchFloat, VectorBatchFloat, VectorBatchIndex)


class VectorQuantizer(nn.Module):
    """Standard vector quantizer for VQVAE.
    
    The codebook is updated using exponential moving average rather than a codebook loss. Also
    supports resetting unused vectors.  
    NOTE things like updating or resetting the codebook are done inside the `forward` function if
    `training` is `True` for the module. This saves us from having to overwrite the training step.
    **However**, this is actually quite dangerous. If we ever run the model in `training` mode
    accidentally, it will incorrectly update the codebook and possibly even trigger resets. Thus, be
    extra careful to run the model in `eval()` mode when not training. Note that `nn.Module` is
    generally created in `training mode`, so it's best to call `eval()` directly.  
    The funny thing here is that due to the combination with GAN training, we have to overwrite
    `train_step` anyway. But this way of updating the codebook still simplifies the code and
    prevents us from having to pass around extra variables or re-computing steps.
    """
    codebook: TabularBatchFloat
    vector_averages: TabularBatchFloat
    n_averages: VectorBatchFloat
    initialized: ScalarBool
    eps: ScalarFloat
    reset_multiplier: ScalarFloat

    @override
    def __init__(self,
                 embedding_dim: int,
                 codebook_size: int,
                 gamma: float,
                 reset_frequency: int = 1000,
                 reset_threshold: float = 0.01,
                 reset_inform: bool = False):
        """Configure the module.
        
        Parameters:
            embedding_dim: Dimensionality of codebook vectors/encoder outputs. Should be equal to
                the `EncoderDecoderConfig.latent_dim` used for the model. Unfortunately, this cannot
                be inferred as it has to be known in `__init__` to create the initial codebook.
            codebook_size: How many codebook vectors to create.
            gamma: Governs update speed of codebook EMA.
            reset_frequency: Codebook usage is checked, and vectors potentially reset, once per this
                many batches.
            reset_threshold: Vectors are reset when their usage falls below this threshold times a
                uniform distribution. Note that "usage" is based on various parameters: Batch size,
                encoded image size, and codebook size. There are `batch_size * encoded_image_size`
                vectors per batch; the codebook will distribute among these. Thus, with a uniform
                distribution, we would expect each code to be used
                `batch_size * image_size / codebook_size` many times. This parameter gives the
                fraction of that number, below which a codebook vector will be reset.
            reset_inform: If `True`, print information when a codebook reset is triggered.
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.codebook_size = codebook_size
        self.gamma = gamma

        self.register_buffer("codebook", torch.randn(codebook_size, embedding_dim))
        self.register_buffer("vector_averages", torch.zeros_like(self.codebook))
        self.register_buffer("n_averages", torch.zeros(codebook_size))

        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("eps", torch.tensor(1e-8))
        self.register_buffer("reset_multiplier", torch.tensor(1.))

        self.reset_count = 0
        self.reset_frequency = reset_frequency
        self.reset_threshold = reset_threshold
        self.reset_inform = reset_inform

    @override
    def forward(self,
                encodings: DataBatchFloat,
                return_indices: bool = False) -> DataBatchFloat | tuple[DataBatchFloat, DataBatchIndex]:
        """Quantization with straight-through estimator.
        
        Parameters:
            encodings: Encoder outputs in convolutional feature map form (`batch x channels x ...`)
            return_indices: If `True`, return not just the quantized vectors, but also an "image"
                with the corresponding codebook indices.

        Returns:
            Either only quantized encodings, or quantized encodings and corresponding codebook
            indices, depending on `return_indices`. Quantizations are sent through the
            "straight-through estimator", meaning that gradients can flow into the encoder. This
            would make them unsuitable for a classic codebook loss, however, as gradients into the
            codebook are cut off! But since we use EMA codebook updates anyway, this is not a
            problem.
        """

        encodings_flat = channels_first_to_last(encodings).reshape(-1, self.embedding_dim)
        if not self.initialized:
            self.init_k_means(encodings_flat)

        raise ValueError("Question! Check the squared_distances function. Can you describe how "
            "this computes distances? It looks kinda weird...")
        distances = squared_distances(encodings_flat, self.codebook)
        closest_indices = torch.argmin(distances, dim=1)
        closest_indices_image = closest_indices.view(-1, *encodings.shape[2:])
        quantized = self.codebook_lookup(closest_indices_image)
        quantized = channels_last_to_first(quantized)

        if self.training:
            self.update(encodings_flat, closest_indices)

        raise ValueError("Question! How do you think this achieves so-called straight-through "
            "estimation?")
        ste = encodings + (quantized - encodings).detach()
        if return_indices:
            return ste, closest_indices_image
        else:
            return ste

    def update(self,
               encodings_flat: TabularBatchFloat,
               indices_flat: VectorBatchIndex):
        """Updates the codebook using exponential moving average.
        
        Parameters:
            encodings_flat: **Flattened** encoder output batch, with spatial dimensions already
                wrapped into the batch axis.
            indices: **Flattened** codebook indices corresponding to `encodings_flat` -- must be a
                vector with the same number of entries as the first dimension of `encodings_flat`.
        """
        raise ValueError("Question (somewhat advanced)! Can you describe in your own words what "
            "this function does?")
        with torch.no_grad():
            flat_indices_oh = torch.nn.functional.one_hot(
                indices_flat, num_classes=self.codebook_size).to(torch.float32)
            update_vectors = flat_indices_oh.T @ encodings_flat
            update_usage = flat_indices_oh.sum(dim=0)

            self.vector_averages.copy_(self.gamma * self.vector_averages
                                       + (1 - self.gamma) * update_vectors)
            self.n_averages.copy_(self.gamma * self.n_averages + (1 - self.gamma) * update_usage)
            self.n_averages.clamp_min_(self.eps)
            self.codebook.copy_(self.vector_averages / self.n_averages[:, torch.newaxis])

            self.reset_count += 1
            if self.reset_frequency is not None and not self.reset_count % self.reset_frequency:
                self.reset_unused(encodings_flat)

    def init_k_means(self,
                     encodings_flat: TabularBatchFloat):
        """Initialize codebook through k-means clustering a batch of encoder outputs."""
        print("Initializing codebook with K-Means!")
        raise ValueError("Question! Why do you think this might be necessary?")
        mean_vectors, assignments = kmeans2(encodings_flat.detach().cpu().numpy().astype(np.float32),
                                            self.codebook_size,
                                            minit="points")
        device = encodings_flat.device

        flat_indices_oh = torch.nn.functional.one_hot(torch.tensor(assignments,
                                                                   dtype=torch.int64,
                                                                   device=device).view(-1),
                                                      num_classes=self.codebook_size).to(torch.float32)
        update_vectors = flat_indices_oh.T @ encodings_flat
        update_usage = flat_indices_oh.sum(dim=0)

        self.codebook.copy_(torch.tensor(mean_vectors, device=device))
        self.vector_averages.copy_(update_vectors)
        self.n_averages.copy_(update_usage)
        self.n_averages.clamp_min_(self.eps)

        self.reset_multiplier.copy_(encodings_flat.shape[0] / self.codebook_size)
        self.initialized.copy_(torch.tensor(True))

    def reset_unused(self,
                     replacement_candidates: TabularBatchFloat):
        """Reset codebook vectors with too low usage to random reference vectors.
        
        Parameters:
            replacement_candidates: Batch of unquantized flattened encoder outputs. New values for
                codebook entries that should be reset are randomly picked from these.
        """
        raise ValueError("Question! Why do we need this reset function? Why can't the model just "
                         "figure out that using more vectors is more good?")

        replacement_candidates = channels_first_to_last(replacement_candidates).reshape(-1, self.embedding_dim)
        reset_indices = torch.nonzero(self.n_averages < self.reset_threshold * self.reset_multiplier)[:, 0]
        if reset_indices.shape[0] > 0:
            replacement_indices = torch.randint(0,
                                                replacement_candidates.shape[0],
                                                size=(len(reset_indices),))
            replacements = replacement_candidates[replacement_indices]
            # NOTE dtype casting required for mixed precision, else this crashes
            self.codebook[reset_indices] = replacements.to(self.codebook.dtype)
            # TODO is there an issue with not updating n_averages, and how would one even do that
            self.vector_averages[reset_indices] = (self.codebook[reset_indices]
                                                   * (self.n_averages[reset_indices, torch.newaxis]
                                                      + 1e-8))
            if self.reset_inform:
                print("triggered codebook reset for these indices:")
                print(reset_indices)

    def codebook_lookup(self,
                        indices: DataBatchIndex) -> DataBatchFloatChannelsLast:
        """Turn codebook indices into the corresponding vectors."""
        return torch.nn.functional.embedding(indices, self.codebook)
