"""Implementation of Glow. This is a chunky one!"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np
import torch
from torch import nn
from torch.distributions import Distribution

from lgm.layers import BlockConfig, BodyConfig, CNNBody
from lgm.ops import spatial_broadcast_index, sum_except
from lgm.types import DataBatchFloat, ScalarBool, ScalarFloat, TabularBatchFloat, VectorBatchFloat
from .base import CouplingFlow, Exp, ScaleFunction


class GlowFlow(CouplingFlow):
    """Full Glow model."""
    @override
    def __init__(self,
                 input_shape: tuple[int, ...],
                 hidden_dims: list[int],
                 level_config: LevelConfig,
                 base_distribution: Distribution,
                 scale_fn: ScaleFunction):
        """Configure the module.
        
        Parameters:
            n_levels: How many levels to build the model for. Each level works at a progressively
                smaller resolution, with part of the input being "factored out".
            hidden_dim_base: Number of channels used in the coupling layers at each level. We use
                as many levels as there are entries in this list!
            level_config: Config for the levels.
            channel_growth_factor: By how much to increase number of hidden channels in the coupling
                layer transformations at each level.
            Remaining: See `CouplingFlow`.
        """
        super().__init__(input_shape, base_distribution, scale_fn)
        self.noise_shapes = []

        self.levels = nn.ModuleList()
        n_channels_data = input_shape[0]
        n_levels = len(hidden_dims)
        for ind, n_hidden in enumerate(hidden_dims):
            self.levels.append(GlowLevel(level_config,
                                         input_channels=4*n_channels_data * 2**ind,
                                         hidden_dim=n_hidden,
                                         scale_fn=scale_fn))
            # each level increases channel count by times 4, half of which are factored to noise.
            # so base 2 exponential.
            noise_channels = 2**(ind + 1) * n_channels_data
            if ind == n_levels - 1:
                # final level does not factor out anything, so keeps full dim instead of half.
                noise_channels *= 2
            # TODO this only works for images, and assumes square shape
            noise_pixels = input_shape[1] // (2**(ind + 1))  # per dimension
            self.noise_shapes.append((noise_channels, noise_pixels, noise_pixels))

    @override
    def transform_forward(self,
                          x: DataBatchFloat) -> tuple[TabularBatchFloat, VectorBatchFloat]:
        """Data -> noise transformation.
        
        Returns the transformed outputs, as well as the total log determinant. After each level
        except the last, half the outputs are split off and "fast-tracked" to the end. Afterwards,
        we concatenate the final remainder with all the split-off to construct the full noise
        vector.
        """
        log_determinant = 0
        h = x
        split_off = []
        for ind, level in enumerate(self.levels):
            h, level_logdet = level.transform_forward(h)
            log_determinant += level_logdet
            # since the layer code transforms the second part given the first,
            # we would hope the second part gets a better "chance" to be more transformed.
            # so I choose to split off the second part... I dunno man.
            if ind < len(self.levels) - 1:
                h, split_here = torch.chunk(h, 2, dim=1)
                split_off.append(split_here.view(x.shape[0], -1))
            else:
                split_off.append(h.view(x.shape[0], -1))
        h = torch.cat(split_off, dim=1)
        return h, log_determinant

    @override
    def transform_backward(self,
                           h: TabularBatchFloat) -> DataBatchFloat:
        """Noise -> data transformation.
        
        Since we have to revert the per-level-split operation, we create the correct per-level noise
        shapes in advance. These are then concatenated with the partially transformed outputs after
        each level.
        """
        level_noises = list(reversed(self.factor_noise(h)))
        x = level_noises[0]
        for ind, level in enumerate(reversed(self.levels)):
            if ind > 0:
                attach_noise = level_noises[ind]
                x = torch.cat((x, attach_noise), dim=1)
            x = level.transform_backward(x)
        return x

    def factor_noise(self,
                     h: TabularBatchFloat) -> list[DataBatchFloat]:
        """Construct the correctly shaped per-level noise components from a full noise vector."""
        noises = []
        for shape in self.noise_shapes:
            total_size = np.prod(shape)
            part = h[:, :total_size]
            h = h[:, total_size:]
            noises.append(part.view(-1, *shape))
        return noises


class GlowLevel(nn.Module):
    @override
    def __init__(self,
                 level_config: LevelConfig,
                 input_channels: int,
                 hidden_dim: int,
                 scale_fn: ScaleFunction):
        """Single level where all coupling layers work at the same resolution.
        
        Parameters:
            level_config: Config for the level.
            input_channels: Number of channels in the data at this level. Note that the affine 
                transformation networks at this level receive *half* of this.
            hidden_dim: Number of channels to use for the networks at this level.
            scale_fn: See `CouplingFlow`.
        """
        super().__init__()
        self.layers = nn.ModuleList()
        affine_channels = input_channels // 2
        for _ in range(level_config.n_layers_per_level):
            body_config = BodyConfig(level_config.n_blocks_per_coupling,
                                     level_filters=[hidden_dim],
                                     final_normact=False)
            # TODO only works for images
            # 2x output channels because we need scale & shift
            transform_fn = nn.Sequential(nn.Conv2d(affine_channels, hidden_dim, kernel_size=1),
                                         CNNBody("down", body_config, level_config.block_config),
                                         nn.Conv2d(hidden_dim, 2*affine_channels, kernel_size=1))

            # initialize final layers to get identity transform
            torch.nn.init.zeros_(transform_fn[-1].weight)
            torch.nn.init.constant_(transform_fn[-1].bias[:affine_channels], 
                                    val=scale_fn.unit_scale_value)
            torch.nn.init.zeros_(transform_fn[-1].bias[affine_channels:])
            self.layers.append(GlowLayer(input_channels,
                                         transform_fn,
                                         scale_fn,
                                         lu_conv=level_config.use_lu_conv))

        self.squeezer = nn.PixelUnshuffle(2)
        self.unsqueezer = nn.PixelShuffle(2)

    @override
    def forward(self,
                inputs: DataBatchFloat) -> tuple[DataBatchFloat, VectorBatchFloat]:
        return self.transform_forward(inputs)

    def transform_forward(self,
                          x: DataBatchFloat) -> tuple[DataBatchFloat, VectorBatchFloat]:
        """Data -> noise transformation.
        
        Returns the transformed outputs, as well as the total log determinant at this level. The
        first operation at each level is to downsample the spatial dimensions and move the variables
        into the channel dimension.

        NOTE that this function will initialize the activation normalization component of each
        coupling layer the first time it is called. Thus, you should make sure the first time you
        call the model is on actual training data, not some placeholder dummy data.
        """
        log_determinant = 0
        h = self.squeezer(x)
        for layer in self.layers:
            if not layer.initialized:
                layer.initialize(h)
            h, layer_logdet = layer.transform_forward(h)
            log_determinant += layer_logdet
        return h, log_determinant

    def transform_backward(self,
                           h: DataBatchFloat) -> DataBatchFloat:
        """Noise -> data transformation."""
        x = h
        for layer in reversed(self.layers):
            x = layer.transform_backward(x)
        return self.unsqueezer(x)


class GlowLayer(nn.Module):
    initialized: ScalarBool

    @override
    def __init__(self,
                 total_channels: int,
                 transform_function: nn.Module,
                 scale_fn: ScaleFunction,
                 lu_conv: bool = True):
        """Single Glow affine coupling layer with invertible 1x1 convolution.
        
        Parameters:
            total_channels: Number of channels in the input to this coupling layer. Note that is NOT
                the number of channels that the transformation network receives, as that will only
                receive half the channels.
            transform_function: Neural network module to be used for the affine transformation.
            scale_fn: See `CouplingFlow`. NOTE that `scale_fn` is only used for the coupling
                layers. LUConv and activation norm use Exp().
            lu_conv: If True, use LU decomposition for the invertible convolution. This can prevent
                issues where the convolution may become non-invertible over the course of training.
                Note that if LU is used, the diagonal is scaled using `scale_fn`.
        """
        super().__init__()
        self.transform_function = transform_function
        self.scale_fn = scale_fn
        self.exp = Exp()

        # TODO images only
        self.actnorm_b = nn.Parameter(torch.zeros(total_channels, 1, 1))
        self.actnorm_s = nn.Parameter(torch.full((total_channels, 1, 1),
                                                 fill_value=self.exp.unit_scale_value))
        self.register_buffer("initialized", torch.tensor(False))

        self.conv = LUConv(total_channels, scale_fn) if lu_conv else InvertibleConv(total_channels)

    @override
    def forward(self,
                inputs: DataBatchFloat) -> tuple[DataBatchFloat, VectorBatchFloat]:
        return self.transform_forward(inputs)

    def transform_forward(self,
                          x: DataBatchFloat) -> tuple[DataBatchFloat, VectorBatchFloat]:
        """Data -> noise transformation.
        
        The layer has to have been initialized beforehand to populate the activation normalization
        component. If you use the model as intended, this should happen automatically the first time
        you call it.
        """
        if not self.initialized:
            raise ValueError("Initialize model plz")
        x = self.actnorm_forward(x)
        x = self.conv(x)
        x1, x2 = self.split_channels(x)
        h1 = x1
        scale_shift = self.transform_function(x1)
        raw_scale, shift = torch.split(scale_shift, scale_shift.shape[1] // 2, dim=1)
        scale = self.scale_fn(raw_scale)
        h2 = scale * x2 + shift
        
        n_spatial_dims = torch.prod(torch.tensor(x.shape[2:]))
        scale_logdet = sum_except(torch.log(scale))
        actnorm_logdet = torch.log(self.exp(self.actnorm_s)).sum() * n_spatial_dims
        conv_logdet = self.conv.logdet_pixel() * n_spatial_dims
        h = torch.cat([h1, h2], dim=1)
        return h, scale_logdet + actnorm_logdet + conv_logdet

    def transform_backward(self,
                           h: DataBatchFloat) -> DataBatchFloat:
        """Noise -> data transformation."""
        if not self.initialized:
            raise ValueError("Backward transform has been called, but model is not initialized. "
                "You MUST first use the forward() call to initialize the actnorm layers.")
        h1, h2 = self.split_channels(h)
        x1 = h1
        scale_shift = self.transform_function(h1)
        raw_scale, shift = torch.split(scale_shift, scale_shift.shape[1] // 2, dim=1)
        x2 = (h2 - shift) / self.scale_fn(raw_scale)

        x = torch.cat([x1, x2], dim=1)
        x = self.conv.inverse(x)
        return self.actnorm_backward(x)

    def split_channels(self,
                       inputs: DataBatchFloat) -> DataBatchFloat:
        """Split data into two parts.
        
        Since we rely on convolutions for channel mixing, we can always split in the same way.
        """
        n_channels = inputs.shape[1]
        return torch.split(inputs, n_channels // 2, dim=1)

    def actnorm_forward(self,
                        x: DataBatchFloat) -> DataBatchFloat:
        return self.exp(self.actnorm_s) * (x + self.actnorm_b)

    def actnorm_backward(self,
                         h: DataBatchFloat) -> DataBatchFloat:
        return h/self.exp(self.actnorm_s) - self.actnorm_b

    def initialize(self,
                   input_batch: DataBatchFloat):
        """Initialize activation norm parameters using input statistics."""
        mean_dims = (0, *range(2, input_batch.dim()))
        broadcast_index = spatial_broadcast_index(input_batch)
        means = input_batch.mean(dim=mean_dims)[broadcast_index]
        stds = torch.std(input_batch, dim=mean_dims)[broadcast_index]

        with torch.no_grad():
            self.actnorm_b.copy_(-means)
            self.actnorm_s.copy_(self.exp.invert(1/stds))
        self.initialized.copy_(torch.tensor(True))


class InvertibleConvBase(nn.Module, ABC):
    """Abstract base class for invertible convolutions.
    
    Subclasses must implement how to compute the forward and backward kernels (`get_kernel()` and
    `compute_inverse_kernel()`, respectively), as well as how to compute the log determinant of the
    kernel matrix (`logdet_pixel()`).

    NOTE caching the inverse conv filter is currently bugged.
    TODO fix it
    """
    @override
    def __init__(self):
        super().__init__()
        self._w_inv_cache = None

    @override
    def forward(self,
                inputs: DataBatchFloat) -> DataBatchFloat:
        """Mix channels using invertible 1x1 convolution."""
        kernel = self.get_kernel()[spatial_broadcast_index(inputs)]
        return torch.nn.functional.conv2d(inputs, kernel)

    def inverse(self,
                inputs: DataBatchFloat) -> DataBatchFloat:
        """Reverse channel mixing."""
        kernel = self.get_inverse_kernel()[spatial_broadcast_index(inputs)]
        return torch.nn.functional.conv2d(inputs, kernel)

    def get_inverse_kernel(self):
        """"Get the kernel for the inverse transformation, and possibly cache it.
        
        Recomputing the inverse each time is wasteful. For generation, we can cache it, and then
        simply grab it for subsequent calls. BUG this doesn't work presumably due to how lightning
        sets models to training or eval mode. We set a cache, but it's not being used ATM.
        """
        #if not self.training and self._w_inv_cache is not None:
        #    return self._w_inv_cache
        # else
        w_inverse = self.compute_inverse_kernel()
        if not self.training:
            self._w_inv_cache = w_inverse
        return w_inverse

    @abstractmethod
    def get_kernel(self):
        """Get the forward convolution kernel."""

    @abstractmethod
    def compute_inverse_kernel(self):
        """Compute the inverse convolution kernel.
        
        This method will always *compute* the kernel. See `get_inverse_kernel()` for a method that
        supports caching, and only computes it when necessary.
        """

    @abstractmethod
    def logdet_pixel(self):
        """Get the log determinant of the kernel.
        
        This is NOT the logdet of the entire 1x1 convolution transformation; rather, we return the
        logdet of the _kernel matrix_, i.e. the transformation at one single pixel/position. For
        training, this needs to be multiplied by the number of spatial dimensions in the data.
        """

    @override
    def train(self,
              mode: bool = True):
        """Clear the cache whenever the model switches back to training mode.
        
        If we didn't do this, the cache would persist during training, and thus end up storing an
        outdated matrix.
        """
        super().train(mode)
        if mode and self._w_inv_cache is not None:
            self._w_inv_cache = None


class InvertibleConv(InvertibleConvBase):
    """Invertible 1x1 convolution using an unconstrained kernel matrix.
    
    Invertibility is guaranteed through devout prayer and regular animal sacrifices. If our faith
    falters, the matrix may become singular, and the world as we know it shall come to an end.
    """
    @override
    def __init__(self,
                 n_channels: int):
        """Initialize kernel with orthogonal matrix.
        
        This is achieved via the QR composition of a `random_normal` matrix. Don't ask me how it
        works...
        """
        super().__init__()
        w_init = torch.linalg.qr(torch.randn(n_channels, n_channels)).Q
        self.w = nn.Parameter(w_init)

    @override
    def get_kernel(self):
        return self.w

    @override
    def compute_inverse_kernel(self):
        return torch.linalg.inv(self.w)

    @override
    def logdet_pixel(self) -> ScalarFloat:
        return torch.slogdet(self.w).logabsdet


class LUConv(InvertibleConvBase):
    """Invertible 1x1 convolution using LU decomposition.
    
    This decomposition allows us to explicitly paramaterize the diagonal of U with non-zero entries,
    which should prevent singularities. This is preferred over the `InvertibleConv` approach.
    """
    permutation: torch.Tensor
    sign_s: torch.Tensor
    lower_mask: torch.Tensor
    lower_diag: torch.Tensor
    upper_mask: torch.Tensor

    @override
    def __init__(self,
                 n_channels: int,
                 scale_fn: ScaleFunction):
        """Initalize various components through LU decomposition of an orthogonal matrix.
        
        `P`, `L`, `U` are the components of the LU decomposition. The two masks are required to
        constrain `L` and `U` to lower/upper diagonal matrices, respectively. `sign_s` is required
        to allow different signs on the diagonal, as we otherwise parameterize it as purely positive
        numbers through `scale_fn`.
        """
        super().__init__()
        self.scale_fn = Exp()#scale_fn
        w_init = torch.linalg.qr(torch.randn(n_channels, n_channels)).Q
        permutation, lower, upper = torch.linalg.lu(w_init)

        self.register_buffer("permutation", permutation)
        self.register_buffer("sign_s", torch.sign(torch.diag(upper)))
        self.register_buffer("lower_mask", torch.tril(torch.ones((n_channels, n_channels)),
                                                  diagonal=-1))
        self.register_buffer("lower_diag", torch.eye(n_channels))
        self.register_buffer("upper_mask", torch.triu(torch.ones((n_channels, n_channels)),
                                                  diagonal=1))

        self.lower = nn.Parameter(lower)
        self.upper = nn.Parameter(upper)
        self.raw_scale = nn.Parameter(self.scale_fn.invert(torch.abs(torch.diag(upper))))

    @override
    def get_kernel(self) -> torch.Tensor:
        lower = self.lower * self.lower_mask + self.lower_diag
        upper = self.upper * self.upper_mask + torch.diag(self.sign_s * self.scale_fn(self.raw_scale))
        return self.permutation @ lower @ upper

    @override
    def compute_inverse_kernel(self):
        return torch.linalg.inv(self.get_kernel())

    @override
    def logdet_pixel(self) -> ScalarFloat:
        return torch.log(self.scale_fn(self.raw_scale)).sum()


@dataclass(frozen=True)
class LevelConfig:
    """Mainly used to bundle some parameters to reduce repetition.

    Otherwise, these would have to be passed to GlowFlow, which does nothing with them besides
    passing through to GlowLevel.

    Parameters:
        n_layers_per_level: Number of coupling layers per level. Do not confuse with neural network
                            layers.
        n_blocks_per_coupling: How many convolutional blocks each coupling layer should have.
        block_config: Each coupling layer will use a series blocks with this config.
        use_lu_conv: See GlowLayer.
    """
    n_layers_per_level: int
    n_blocks_per_coupling: int
    block_config: BlockConfig
    use_lu_conv: bool = True
