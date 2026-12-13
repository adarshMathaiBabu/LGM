"""This module implements a generic VAE model.

This is in itself fully functional, although more specialized versions (e.g. with analytic KL
divergence) are possible.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, override

import torch
from torch.distributions import Distribution

from lgm.layers import ClassEmbedding, EncoderDecoderConfig
from lgm.models.autoencoder import Autoencoder, Likelihood
from lgm.ops import sum_except
from lgm.types import DataBatchFloat, ScalarFloat, TabularBatchFloat, VectorBatchIndex


class VAE(Autoencoder):
    """Wrapper for VAE with arbitrary posterior and prior."""
    @override
    def __init__(self,
                 likelihood: Likelihood,
                 enc_dec_config: EncoderDecoderConfig,
                 posterior: PosteriorFamily,
                 conditioning_net: ClassEmbedding | None = None,
                 prior: Distribution | None = None):
        """Configure the module.

        Parameters:
            posterior: Represents the family for the posterior distribution. We cannot create a
                single `Distribution` instance here, as the parameters depend dynamically on the
                encoder outputs.
            conditioning_net: `ClassEmbedding` instance that embeds class labels.
            prior: `torch.Distribution` instance representing `p(z)`, i.e. the prior distribution on
                the latent space. If not given, will get it from the `posterior.get_prior()` method.
                Note, this is expected to be a univariate distribution, e.g.
                `Normal(loc=0., scale=1.)`, *not* a multivariate one like `MultivariateNormal`. This
                slightly reduces our flexibility by having all dimensions be the same distribution,
                as well as imposing independence between dimensions, but that's okay. If `None`,
                the prior is chosen from the posterior family.
            Remaining: See `lgm.models.autoencoder.Autoencoder`.
        """
        super().__init__(likelihood=likelihood,
                         enc_dec_config=enc_dec_config,
                         conditioning_net=conditioning_net,
                         latent_multiplier=posterior.n_parameters)
        if prior is None:
            prior = posterior.get_prior()
        self.posterior = posterior
        self.prior = prior
        self.prior_dim = self.decoder.latent_units

        self.is_conditional = conditioning_net is not None

    @override
    def forward(self,
                inputs: DataBatchFloat,
                conditioning: VectorBatchIndex | None = None,
                map_to_expected: bool = False) -> DataBatchFloat:
        """Apply the VAE.

        Note that this call is *stochastic* in that we take samples from the encoder distribution.
        Each time you apply this method to the same inputs, you will get different results!
        
        Parameters:
            inputs: Batch of inputs.
            conditioning: Batch of labels to condition on.
            map_to_expected: If `True,` model outputs (distribution parameters) are mapped to
                expected values. Only with this flag will you get "true" reconstructions.

        Returns:
            Reconstruction parameters or expected values, depending on `map_to_expected`.
        """
        reconstructions = self.decoder(self.sample_codes(inputs, conditioning=conditioning),
                                       conditioning=conditioning)
        if map_to_expected:
            reconstructions = self.expected_value(reconstructions)
        return reconstructions

    def encoding_parameters(self,
                            inputs: DataBatchFloat,
                            conditioning: VectorBatchIndex | None = None) -> tuple[TabularBatchFloat, ...]:
        """Get encoding distribution parameters and split into corresponding parts.

        The encoder is applied, returning *all* parameters for the posterior distributions at each
        latent dimension. The output is then split into equal-sized parts along the feature axis,
        one per distribution parameter. For example, in the Gaussian posterior case, there would be
        two parts: Means and log variances (or however the variances are parameterized).
        
        Paramters:
            inputs: Batch of data space inputs.
            conditioning: Batch of labels to condition on.

        Returns:
            Tuple with one element per distribution parameter, each of shape
            `(batch, self.prior_dim)`.
        """
        parameters = self.encoder(inputs, conditioning=conditioning)
        split_parameters = torch.chunk(parameters, chunks=self.posterior.n_parameters, dim=1)
        return split_parameters

    def sample_codes(self,
                     inputs: DataBatchFloat,
                     conditioning: VectorBatchIndex | None = None) -> TabularBatchFloat:
        """Shortcut for self.posterior.reparameterized_sample(self.encoding_parameters(inputs)).
        
        This combines getting posterior parameters (i.e. encoding) and sampling.
        """
        return self.posterior.reparameterized_sample(
            self.encoding_parameters(inputs, conditioning=conditioning))

    def kl_divergence(self,
                      parameters: tuple[TabularBatchFloat, ...],
                      samples_per_q: int = 1) -> ScalarFloat:
        """Generic KL divergence implementation.
        
        For VAE training, we require `E_q[log q - log p]`, i.e. the expected value over `q(z|x)`
        of the difference of posterior/prior log probabilities. This can be estimated via Monte
        Carlo sampling, just as we are averaging an expected value for the reconstruction loss.

        Note that we could simply re-use the samples we need to take anyway to put them into the
        decoder for the reconstruction loss. However, that would complicate the interface for this
        function, as this generic version requires samples (for computation) *and* parameters (to
        get the posterior), whereas more specific VAE versions (like `VAEGauss`) can compute the
        divergence based on parameters only. Thus we take new samples here just so that the function
        only requires `parameters` as input.
        """
        parameters = tuple(torch.repeat_interleave(param, repeats=samples_per_q, dim=0)
                           for param in parameters)
        posterior_samples = self.posterior.reparameterized_sample(parameters)
        posterior_distribution = self.posterior.from_parameters(parameters)
        return sum_except(posterior_distribution.log_prob(posterior_samples)
                          - self.prior.log_prob(posterior_samples)).mean()

    @torch.inference_mode
    def generate(self, 
                 n_samples: int | None = None,
                 conditioning: VectorBatchIndex | None = None) -> DataBatchFloat:
        """Generate data samples via decoding samples from latent prior.
        
        Parameters:
            n_samples: Number of samples to generate. Ignored if `conditioning` is given.
            conditioning: Vector of conditioning information (labels). If not given, `n_samples`
                must be given, and an appropriate amount of labels is randomly sampled.

        Returns:
            Batch of generated samples.
        """
        if self.is_conditional and conditioning is None:
            conditioning = torch.randint(0, self.decoder.conditioning_net.n_classes, size=(n_samples,))
        elif self.is_conditional and n_samples is not None:
            print("Warning! n_samples supplied to conditional model; argument will be ignored!")
        elif not self.is_conditional and conditioning is not None:
            print("Warning! conditioning supplied to unconditional model; argument will be ignored!")

        device = next(self.parameters()).device
        if conditioning is not None:
            conditioning = conditioning.to(device)
            codes = torch.randn(conditioning.shape[0], self.prior_dim, device=device)
        else:
            codes = torch.randn(n_samples, self.prior_dim, device=device)
        return self.expected_value(self.decoder(codes, conditioning=conditioning))


class PosteriorFamily(ABC):
    """Parameterizes posterior distribution depending on given parameters.
    
    The parameters are usually returned by the VAE encoder.
    """
    n_parameters: ClassVar[int]

    @abstractmethod
    def from_parameters(self,
                        parameters: tuple[TabularBatchFloat, ...]) -> Distribution:
        """Create concrete posterior distribution conditioned on input `x` from parameters.
        
        Parameters:
            parameters: Distribution parameters. These should be as output by a
                `VAE.encoding_parameters()` call.

        Returns:
            `torch.Distribution` object for the posterior using the given parameters.
        """

    @abstractmethod
    def reparameterized_sample(self,
                               parameters: tuple[TabularBatchFloat, ...],
                               samples_per_q: int = 1) -> TabularBatchFloat:
        """Draw posterior samples using the reparameterization trick.
        
        This is crucial for keeping differentiability in the VAE.

        Parameters:
            parameters: As for the `from_parameters()` method.
            samples_per_q: Take this many samples from each distribution. If larger than 1, total
                batch size is increased by this factor, and output will first contain all samples
                for the first element in the `parameters` batch, then all samples for the second,
                etc.

        Returns:
            Batch of samples from `q(z|x)`.
        """

    @abstractmethod
    def get_prior(self) -> Distribution:
        """Get a corresponding simple prior distribution.
        
        For example, for a Gaussian posterior, this could be the Standard Gaussian.
        """
