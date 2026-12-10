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
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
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
        
        input_batch = input_batch.view(input_batch.shape[0], -1)
        # use -1 for start token, but internally the AR model will +1 all indices, so it will be 0
        # also we get rid of the final token, since it doesn't predict anything after
        with_start_token = torch.cat((-1*torch.ones(input_batch.shape[0], 1,
                                                    dtype=torch.int64, device=self.device),
                                      input_batch[:, :-1]), dim=1)

        predictions = self.model.autoregressor(with_start_token, self.attention_dropout)
        predictions = channels_last_to_first(predictions)
        cross_entropy = self.loss_fn(predictions, input_batch)

        accuracies = {}
        for k in self.accuracy_k:
            accuracies[f"top_{k}_accuracy"] = top_k_accuracy(predictions,
                                                             input_batch,
                                                             k,
                                                             sequence=True)
        self.log_metrics(tag, {"cross_entropy": cross_entropy} | accuracies)
        return cross_entropy

    @override
    def train(self,
              mode: bool = True):
        return_val = super().train(mode)
        self.model.vqvae.eval()
        return return_val
