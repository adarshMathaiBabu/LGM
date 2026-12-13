from typing import override

import torch
from torch import nn

from lgm.types import DataBatchFloat, DataBatchFloatChannelsLast, DataBatchIndex
from .vq import VectorQuantizer


class ResidualVQ(nn.Module):
    @override
    def __init__(self,
                 n_codebooks: int,
                 embedding_dim: int,
                 codebook_size: int,
                 gamma: float,
                 reset_frequency: int = 1000,
                 reset_threshold: float = 0.01,
                 reset_inform: bool = False):
        """Configure the module.

        Parameters:
            n_codebooks: How many codebooks/quantizers to create.
            Other: Arguments to `VectorQuantizer`.
        """
        super().__init__()
        self.n_codebooks = n_codebooks
        self.quantizers = nn.ModuleList([VectorQuantizer(embedding_dim, codebook_size, gamma,
                                                         reset_frequency, reset_threshold, reset_inform)
                                         for _ in range(n_codebooks)])

    @override
    def forward(self,
                encodings: DataBatchFloat,
                return_indices: bool = False) -> DataBatchFloat | tuple[DataBatchFloat, DataBatchIndex]:
        """Residual quantization with straight-through estimator.
        
        Parameters:
            See: `VectorQuantizer.forward()`.

        Returns:
            See `VectorQuantizer.forward()`. Note that with `return_indices=True`, the index "image"
            has multiple channels, one per quantizer/codebook.
            # TODO return typing is not correct, as `DataBatchIndex` has no channels.
        """
        residual = encodings
        quantized_total = torch.zeros_like(encodings)
        if return_indices:
            all_indices = []
        for quantizer in self.quantizers:
            quantized_here = quantizer(residual, return_indices=return_indices)
            if return_indices:
                quantized_here, indices_here = quantized_here
                all_indices.append(indices_here)
            residual = residual - quantized_here
            quantized_total = quantized_total + quantized_here

        ste = encodings + (quantized_total - encodings).detach()
        if return_indices:
            closest_indices_image = torch.stack(all_indices, dim=1)
            return ste, closest_indices_image
        else:
            return ste

    @torch._dynamo.disable
    def init_k_means(self,
                     encodings: DataBatchFloat):
        """Initialize each codebook via k-means on the residual."""
        with torch.no_grad():
            for quantizer in self.quantizers:
                quantizer.init_k_means(encodings)
                encodings = encodings - quantizer(encodings)
            
    def codebook_lookup(self,
                        indices: DataBatchIndex) -> DataBatchFloatChannelsLast:
        # TODO TYPING
        # accept channel-stack of indices, index each codebook and add
        """Turn codebook indices into the corresponding vectors."""
        embeddings = [self.quantizers[ind].codebook_lookup(indices[:, ind])
                      for ind in range(len(self.quantizers))]
        return torch.stack(embeddings).sum(axis=0)
