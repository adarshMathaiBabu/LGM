"""This module implements a lightning module for training a Flow model.

No matter how complex the interals, all Flow models follow the same recipe. We merely have to
optimize the (log-)likelihood.
"""
from typing import Literal, override

import torch

from lgm.models import TrainingModuleBase
from lgm.optimizers import OptimizationConfig
from lgm.types import DataBatchFloat, LabelBatch, ScalarFloat
from lgm.utils import rescale_likelihood
from .model import CouplingFlow


class FlowTrainingModule(TrainingModuleBase[CouplingFlow]):
    """Lightning module for a Flow model.

    We can compute negative log-likelihood and optimize it directly. No lower bounds, no
    approximations. 
    It is recommended to add a `GenerationLogging` callback for subjective evaluation of generation
    quality."""
    @override
    def __init__(self,
                 model: CouplingFlow,
                 optimization_config: OptimizationConfig,
                 scale_multiplier: float = 256.):
        """Configure the module.

        Parameters:
            model: `CouplingFlow` (or rather, model inheriting from it) instance.
            optimization_config: See `TrainingModuleBase`.
            scale_multiplier: See `lgm.utils.rescale_likelihood`. Will not affect training loss,
                only the reported NLL.
        """
        super().__init__(model=model,
                         optimization_config=optimization_config)
        self.scale_multiplier = scale_multiplier

    @override
    def core_step(self,
                  tag: Literal["train", "val", "test"],
                  batch: tuple[DataBatchFloat, LabelBatch],
                  batch_index: int) -> ScalarFloat:
        """Compute negative log-likelihood for training.

        Parameters:
            See: `TrainingModuleBase`.

        Returns:
            Scalar loss for the batch.
        """
        input_batch, _ = batch
        raise NotImplementedError("How can we compute the negative log likelihood? Maybe the flow "
            "models have some useful function. Remember, NEGATIVE log likelihood is our loss.")

        loss = None.mean()  # remember batch-axis mean
        # convert to bits/dim metric for better comparison between models
        with torch.inference_mode():
            nll = rescale_likelihood(loss,
                                     input_batch,
                                     self.scale_multiplier,
                                     self.trainer.datamodule.normalizer.log_inverse_jacobian)

        self.log_metrics(tag,
                         {"flow_loss": loss,
                          "negative_log_likelihood": nll})
        return loss
