"""Implements a base class for coupling flows, plus some scaling functions."""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import ClassVar, override

import numpy as np
import torch
from torch.distributions import Distribution
from torch import nn

from lgm.ops import sum_except
from lgm.types import DataBatchFloat, TabularBatchFloat, VectorBatchFloat


class CouplingFlow(nn.Module, ABC):
    """Base class for coupling flows.
    
    To be honest, it could probably serve as base class for other flows, as well, but we will only
    consider some coupling flows. Working models will have to instantiate `transform_forward`
    and `transform_backward`. The former includes the log determinant of the jacobian. Usually,
    these transforms will consist of calling a bunch of coupling layers in sequence, plus maybe some
    stuff in-between or afterwards.

    TODO implement forward-backward sanity check.
    """
    def __init__(self,
                 input_shape: tuple[int, ...],
                 base_distribution: Distribution,
                 scale_fn: ScaleFunction):
        """Configure the module.
        
        Parameters:
            input_shape: As usual, the module is by default not aware of the input size. We need
                this to figure out theshape of the noise components at the various levels for Glow,
                and to reshape from vector to data shape for NICE.
            base_distribution: Simple distribution that the flow will aim to transform the data
                distribution to. NOTE this should be a univariate distribution, i.e. something like
                `torch.distributions.Normal`, NOT `MultivariateNormal`.
            scale_fn: Should be a function mapping real numbers to strictly positive numbers to
                parameterize scaling operations. `Exp` is a reasonable choice, but can be
                numerically unstable. `Softplus` tends to be much more stable, but can sometimes
                lead to worse performance/slow learning. `Bounded` has a limited range, making
                explosion or collapse near impossible, but a bounded range is not appropriate for
                some parts of the models we look at.
        """
        super().__init__()
        total_dim = int(np.prod(input_shape))
        self.total_dim = total_dim
        self.input_shape = input_shape
            
        self.base_distribution = base_distribution
        self.scale_fn = scale_fn
        
    def forward(self,
                inputs: DataBatchFloat) -> tuple[TabularBatchFloat, VectorBatchFloat]:
        """Apply the model.

        We have arbitrarily decided that this is the "forward" direction (data to noise).

        Parameters:
            inputs: Data space inputs.

        Returns:
            Inputs transformed to simple distribution and log-determinant of transformation.
        """
        return self.transform_forward(inputs)

    @abstractmethod
    def transform_forward(self,
                          x: DataBatchFloat) -> tuple[TabularBatchFloat, VectorBatchFloat]:
        """Forward transformation (data -> noise) of the flow.
        
        Parameters:
            x: Data space inputs.

        Returns:
            Inputs transformed to simple distribution and log-determinant of transformation. We
            expect transformed inputs in flattened shape, and the log-determinant to be a batch-size
            vector.
        """

    @abstractmethod
    def transform_backward(self,
                           h: TabularBatchFloat) -> DataBatchFloat:
        """Backward transformation (noise -> data) of the flow.
        
        Parameters:
            h: Samples from simple distribution.

        Returns:
            Simple distribution samples transformed to data space.
        """
            
    def log_p(self,
              inputs: DataBatchFloat) -> VectorBatchFloat:
        """Compute log probability of a batch of data.
        
        Parameters:
            inputs: Batch of real data samples.

        Returns:
            Batch-size vector of log probabilities for each data sample.
        """
        back_to_basics, log_determinant = self(inputs)
        raise NotImplementedError("Oh no, what do we do with the log_determinant again? I forgot. "
            "I guess we need to combine it with base_prob somehow.")
        base_prob = sum_except(self.base_distribution.log_prob(back_to_basics))
        return None

    def generate(self,
                 n_samples: int,
                 temperature: float = 1.) -> DataBatchFloat:
        """Generate a batch of data.
        
        Parameters:
            n_samples: How many samples to generate.
            temperature: Optional scaling on base distribution samples. Empirically, values slightly
                below 1 (e.g. 0.7-0.9 or so) can lead to somewhat better sample quality, at the cost
                of diversity and sometimes level of detail.

        Returns:
            Batch of generated data.
        """
        device = next(self.parameters()).device
        base = self.base_distribution.sample((n_samples, self.total_dim)).to(device) * temperature
        raise NotImplementedError("How do we apply the Flow model to the simple distribution "
            "samples? Be careful which direction to use!")
        return None


class ScaleFunction(nn.Module, ABC):
    """Base class for scaling functions.
    
    Generally intended to turn arbitrary real values into strictly positive numbers. While not
    strictly necessary, mapping to negative values usually does not improve modeling power, and
    including 0 in the output value range is very dangerous.
    """
    unit_scale_value: ClassVar[float]

    # TODO questionable typing -- can also apply to vectors, scalars... need AnyFloat
    @abstractmethod
    def forward(self,
                raw_scale: DataBatchFloat) -> DataBatchFloat:
        """Turn raw scale parameters into actual scaling values."""
        pass

    @abstractmethod
    def invert(self,
               scale: DataBatchFloat) -> DataBatchFloat:
        """Invert scaling values to raw parameters."""
        pass


class Exp(ScaleFunction):
    """Exponential scaling function.
    
    This is mathematically convenient, as we often need the log scalers, which in this case are
    just the `raw_scale` values. However, due to the fast growth of the exponential function, this
    can lead to numerical instability.
    """
    unit_scale_value: ClassVar[float] = 0.

    @override
    def forward(self,
                raw_scale: DataBatchFloat) -> DataBatchFloat:
        return torch.exp(raw_scale)

    @override
    def invert(self,
               scale: DataBatchFloat) -> DataBatchFloat:
        return torch.log(scale)


class Softplus(ScaleFunction):
    """Softplus scaling function.
    
    Compared to exp, this can sometimes lead to slower initial learning, but with much better
    stability. Should probably be your preferred choice for scaling function.
    """
    unit_scale_value: ClassVar[float] = math.log(math.e - 1)

    @override
    def forward(self,
                raw_scale: DataBatchFloat) -> DataBatchFloat:
        return torch.nn.functional.softplus(raw_scale)

    @override
    def invert(self,
               scale: DataBatchFloat) -> DataBatchFloat:
        return torch.log(torch.expm1(scale))


class Bounded(ScaleFunction):
    """Bounded scaling function.
    
    This bounds outputs in the open interval `(exp(-constant), exp(constant))`. This prevents any
    one scaling layer from taking on too extreme values, which should help stabilize large and deep
    models. Not recommended to use this for NICE, as that model only as a single scaling layer,
    which would thus be very restricted in its scaling range. For Glow, since we have many scaling
    opportunities, this should perform fine.
    """
    unit_scale_value: ClassVar[float] = 0.

    @override
    def __init__(self,
                 constant: float = 1.5):
        """Configure the function.
        
        Parameters:
            constant: Value to scale the exponential. With the default 1.5, possible outputs range
                from about 0.22 to 4.48.
        """
        super().__init__()
        self.constant = constant

    @override
    def forward(self,
                raw_scale: DataBatchFloat) -> DataBatchFloat:
        return torch.exp(self.constant * torch.tanh(raw_scale))

    @override
    def invert(self,
               scale: DataBatchFloat) -> DataBatchFloat:
        return torch.atanh(torch.log(scale) / self.constant)
