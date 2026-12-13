"""Latent Autoregressive Prior (LARP) for modeling the codebook space learned by a VQVAE."""
from .model import ARTransformer, LARP
from .training import LARPTrainingModule

from .residual.model import RARTransformer
from .residual.model import RLARP
from .residual.training import RLARPTrainingModule
