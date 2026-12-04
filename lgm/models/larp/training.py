"""Code for training autoregressive (LARP) models."""
from typing import Literal, override

import torch
from torch import nn

from lgm.models import TrainingModuleBase
from lgm.ops import channels_last_to_first
from lgm.optimizers import OptimizationConfig
from lgm.types import DataBatchFloat, LabelBatch, ScalarFloat
from lgm.utils import top_k_accuracy
from .model import LARP


class LARPTrainingModule(TrainingModuleBase[LARP]):
    """Lightning module for training autoregressive models on VQVAE code space."""
    @override
    def __init__(self,
                 model: LARP,
                 optimization_config: OptimizationConfig,
                 encode_on_the_fly: bool = True,
                 label_smoothing: float = 0.,
                 attention_dropout: float = 0.,
                 accuracy_k: int | list[int] = 1):
        """Configure the module.

        Parameters:
            model: `LARP` instance.
            optimization_config: See `TrainingModuleBase`.
            encode_on_the_fly: If `True`, data is assumed to be "raw" inputs, i.e. images, audio
                etc., and is encoded by the LARP's VQ encoder. This is somewhat inefficient, as we
                could just encode the dataset once in advance. However, this setup is much simpler
                to implement.
            label_smoothing: Applies label smoothing to the otherwise one-hot labels.
            attention_dropout: Each entry in the autoregressive attention mask is removed with this
                probability. This is not really a standard technique, but easy to implement, and
                may reduce overfitting my preventing the model from overly focusing on single
                tokens for prediction.
            accuracy_k: Report top-k accuracy metric for these values of k. The default 1 only
                reports standard accuracy. Higher k count a "hit" as long as the correct answer is
                in the top-k predictions.
        """
        if label_smoothing:
            raise ValueError("label_smoothing not tested, please don't use lol.")

        super().__init__(model=model,
                         optimization_config=optimization_config)
        self.encode_on_the_fly = encode_on_the_fly
        raise NotImplementedError("What is the correct loss function again? Recall that our model "
            "has to predict what the next codebook vector should be, and it only has to say *which "
            "one*, not produce the actual vector. So this is effectively a classification problem! "
            "What's the typical loss for classification tasks?")
        self.loss_fn = None
        self.attention_dropout = attention_dropout
        self.accuracy_k = [accuracy_k] if isinstance(accuracy_k, int) else accuracy_k

    @override
    def core_step(self,
                  tag: Literal["train", "val", "test"],
                  batch: tuple[DataBatchFloat, LabelBatch],
                  batch_index: int) -> ScalarFloat:
        """Compute cross-entropy loss & accuracy metric for training.

        Parameters:
            See: `TrainingModuleBase`.

        Returns:
            Scalar loss for the batch.
        """
        input_batch, _ = batch
        if self.encode_on_the_fly:
            self.model.vqvae.eval()
            with torch.no_grad():
                input_batch = self.model.vqvae.enquantize(input_batch)

        raise NotImplementedError("The Transformer model requires data to be a sequence! So you "
            "should reshape our 'code images' from (b x h x w) to (b x t) where t = h*w.")
        input_batch = None
        # use -1 for start token, but internally the AR model will +1 all indices, so it will be 0
        # also we get rid of the final token, since it doesn't predict anything after
        with_start_token = torch.cat((-1*torch.ones(input_batch.shape[0], 1,
                                                    dtype=torch.int64, device=self.device),
                                      input_batch[:, :-1]), dim=1)

        predictions = self.model.autoregressor(with_start_token, self.attention_dropout)
        # for some reason the loss function you should choose requires channels_first format for
        # predictions
        predictions = channels_last_to_first(predictions)
        unnamed_loss = self.loss_fn(predictions, input_batch)

        accuracies = {}
        for k in self.accuracy_k:
            accuracies[f"top_{k}_accuracy"] = top_k_accuracy(predictions,
                                                             input_batch,
                                                             k,
                                                             sequence=True)
        raise ValueError("Please remember to give the metric a proper name after you have chosen "
            "a loss function. :) Else it will be very sad.")
        self.log_metrics(tag, {"unnamed_loss": unnamed_loss} | accuracies)
        return unnamed_loss

    @override
    def train(self,
              mode: bool = True):
        return_val = super().train(mode)
        self.model.vqvae.eval()
        return return_val
