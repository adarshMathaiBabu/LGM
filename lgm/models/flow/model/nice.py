"""Implementation of NICE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, override

import torch
from torch import nn
from torch.distributions import Distribution

from lgm.types import DataBatchFloat, TabularBatchFloat, VectorBatchFloat
from .base import CouplingFlow, ScaleFunction


class NiceFlow(CouplingFlow):
    """Full NICE model. It isn't that nice in terms of performance, though."""
    @override
    def __init__(self,
                 input_shape: tuple[int, ...],
                 n_layers: int,
                 transform_config: MLPConfig,
                 base_distribution: Distribution,
                 scale_fn: ScaleFunction):
        """Configure the module.
        
        Parameters:
            n_layers: How many coupling layers to use for the model. Do not confuse this with neural
                network layers!
            transform_config: Config for the MLPs responsible for actually transforming data in the
                coupling layers.
            Remaining: See `CouplingFlow`.
        """
        super().__init__(input_shape, base_distribution, scale_fn)

        self.coupling_layers = nn.ModuleList()
        transform_options = ["one", "two"]
        for coupling_index in range(n_layers):
            self.coupling_layers.append(NiceLayer(self.total_dim,
                                                  transform_config,
                                                  transform_options[coupling_index % 2]))

        self.scaler = nn.Parameter(torch.full((self.total_dim,),
                                              fill_value=scale_fn.unit_scale_value))

    @override
    def transform_forward(self,
                          x: DataBatchFloat) -> tuple[TabularBatchFloat, VectorBatchFloat]:
        h = x.view(x.shape[0], self.total_dim)  # flatten for MLP
        raise NotImplementedError("How do we transform data x to latent h? Apply the coupling "
            "layers and diagonal scaling. Don't forget to apply self.scale_fn to the scaler!")

        h = ...

        log_determinant = torch.log(self.scale_fn(self.scaler)).sum()
        return h, log_determinant

    @override
    def transform_backward(self,
                           h: TabularBatchFloat) -> DataBatchFloat:
        raise NotImplementedError("How do we transform latent h to data x? Do everything in "
            "reverse! FIRST revert the scaling, then run the coupling layers in reverse.")
        x = ...
        x = x.view(-1, *self.input_shape)
        return x


class NiceLayer(nn.Module):
    """NICE additive coupling layer."""
    @override
    def __init__(self,
                 in_dim: int,
                 transform_config: MLPConfig,
                 transform_part: Literal["one", "two"]):
        """Configure the coupling layer.
        
        Parameters:
            in_dim: Total number of variables in input.
            transform_config: Used to configure the shift transform.
            transform_part: One of `"one"` or `"two"`; which part of the input to transform.
                The other is passed through unchanged.

        Raises:
            ValueError: If `transform_part` is invalid.
        """
        super().__init__()
        self.transform_function = MLPTransform(in_dim // 2, transform_config)
        
        if transform_part not in ["one", "two"]:
            raise ValueError(f"transform_part must be 'one' or 'two', got {transform_part}")
        self.transform_part = transform_part

    @override
    def forward(self,
                inputs: TabularBatchFloat) -> TabularBatchFloat:
        """Apply the forward direction of the coupling layer."""
        return self.transform_forward(inputs)
    
    def transform_forward(self,
                          x: TabularBatchFloat) -> TabularBatchFloat:
        """Data -> noise transformation.
        
        The coupling layers in a model should alternatingly transform the first or second part of
        the input, leaving the rest unchanged. This could be implemented more "elegantly" by always
        transforming the *same* part of the input, but reversing (or generally permuting) the
        channel order between coupling layers. However, this is somewhat harder to understand and
        more error-prone, so we stick to the more explicit version.

        Parameters:
            x: Input to transform in the direction of the simple distribution.

        Returns:
            Output with one half transformed (shifted) based on the other.
        """
        x1, x2 = self.split_even_odd(x)
        if self.transform_part == "two":
            h1 = x1
            h2 = x2 + self.shift(x1)
        else:
            h1 = x1 + self.shift(x2)
            h2 = x2
        together = torch.stack([h1, h2], dim=-1)
        return together.view(*x.shape)
    
    def transform_backward(self,
                           h: TabularBatchFloat) -> TabularBatchFloat:
        """Noise -> data transformation.
        
        Parameters:
            h: Input to transform in the direction of the data distribution.

        Returns:
            Output with one half transformed (shifted) based on the other, undoing the forward
            transform.
        """
        h1, h2 = self.split_even_odd(h)
        raise NotImplementedError("How to transform h1 and h2 to get the proper reverse x1 and x2?")
        x1 = ...
        x2 = ...
        together = torch.stack([x1, x2], dim=-1)
        return together.view(*h.shape)
    
    def shift(self,
              input_part: TabularBatchFloat) -> TabularBatchFloat:
        """Compute the shift function based on one part of the input.
        
        This just wraps the transform function module.

        Parameters:
            input_part: The part (half) of the input that the shift should be computed based on.
                NOTE that this is generally NOT the part that is being transformed!

        Returns:
            Shift to apply to the *other* data half.
        """
        return self.transform_function(input_part)
    
    def split_even_odd(self,
                       inputs: TabularBatchFloat) -> tuple[TabularBatchFloat, TabularBatchFloat]:
        """Split input into two parts corresponding to even and odd indices.
        
        Note that for images, this will lead to a column-wise split. A checkerboard pattern would
        likely be better. However, that is not as quick to implement. We're not trying too hard to
        make NICE work.

        Parameters:
            inputs: Inputs to split.

        Returns:
            Two tensors containing even and odd columns of `inputs`, respectively.
        """
        even_inds = torch.arange(0, inputs.shape[1], 2)
        odd_inds = torch.arange(1, inputs.shape[1], 2)
        even = inputs[:, even_inds]
        odd = inputs[:, odd_inds]
        return even, odd


class MLPTransform(nn.Sequential):
    """Bare-bones MLP for computing shift transform in coupling layers."""
    @override
    def __init__(self,
                 in_dim: int,
                 config: MLPConfig):
        """Configure the module.
        
        Parameters:
            in_dim: Number of input units, which also doubles as output units. Should generally be
                    half the data size, as only one half is transformed.
            config: `MLPConfig`. It configures the MLP.
        """
        layers = []
        for ind in range(config.n_layers):
            layers.extend([nn.Linear(in_dim if ind == 0 else config.hidden_dim, config.hidden_dim),
                           nn.GroupNorm(config.n_groups, config.hidden_dim),
                           config.activation()])
        layers.append(nn.Linear(config.hidden_dim, in_dim))
        super().__init__(*layers)


@dataclass
class MLPConfig:
    """Bare-bones config for bare-bones MLP.

    Parameters:
        hidden_dim: Size for hidden layers.
        n_layers: Number of hidden layers. Network will include an additional output layer.
        n_grous: Number of groups for `GroupNorm`. We do not allow other normalizations.
        activation: Activation function type. NOT instantiated activation! E.g. `nn.ReLU`, *not*
            `nn.ReLU()`.
    """
    hidden_dim: int
    n_layers: int
    n_groups: int = 32
    activation: type[nn.Module] = nn.Mish
