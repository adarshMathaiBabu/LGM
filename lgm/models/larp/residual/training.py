"""Code for training autoregressive (LARP) models."""
from typing import Literal, override

import torch
from torch import nn

from lgm.models import TrainingModuleBase
from lgm.ops import channels_last_to_first
from lgm.optimizers import OptimizationConfig
from lgm.types import DataBatchFloat, LabelBatch, ScalarFloat
from lgm.utils import top_k_accuracy
from .model import RLARP


class RLARPTrainingModule(TrainingModuleBase[RLARP]):
    """Like LARP but with more R."""
    @override
    def __init__(self,
                 model: RLARP,
                 optimization_config: OptimizationConfig,
                 encode_on_the_fly: bool = True,
                 label_smoothing: float = 0.,
                 attention_dropout: float = 0.,
                 accuracy_k: int | list[int] = 1):
        """Configure the module.

        NOTE that we currently don't compute accuracy mainly due to laziness. So `accuracy_k` is
        ignored.

        Parameters:
            See: `LARPTrainingModule`.
        """
        if label_smoothing:
            raise ValueError("label_smoothing not tested, please don't use lol.")

        super().__init__(model=model,
                         optimization_config=optimization_config)
        self.encode_on_the_fly = encode_on_the_fly
        #self.pad_index = self.model.vqvae.quantizer.quantizers[0].codebook_size
        self.pad_index = self.model.autoregressor.n_outputs

        # NOTE we ignore pad_index is loss calculation, as this one as trivial to predict and our
        # loss would be overly optimistic
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing,
                                           ignore_index=self.pad_index)
        self.attention_dropout = attention_dropout
        #self.accuracy_k = [accuracy_k] if isinstance(accuracy_k, int) else accuracy_k
        self.n_codebooks = self.model.autoregressor.n_codebooks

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

        
        input_batch = input_batch.view(input_batch.shape[0], self.n_codebooks, -1)
        # we use n_outputs as the padding token (regular tokens are from 0 to n_outputs-1).
        # this makes it easy to remove it later.
        with_dummies = torch.stack([torch.nn.functional.pad(input_batch[:, ind],
                                                            pad=(ind, self.n_codebooks-1-ind),
                                                            value=self.pad_index)
                                    for ind in range(self.n_codebooks)],
                                   dim=1)
        # use -1 for start token, but internally the AR model will +1 all indices, so it will be 0
        # also we get rid of the final token, since it doesn't predict anything after
        with_start_token = torch.cat((-1*torch.ones(input_batch.shape[0], self.n_codebooks, 1,
                                                    dtype=torch.int64, device=self.device),
                                      with_dummies[:, :, :-1]), dim=2)

        predictions = self.model.autoregressor(with_start_token, self.attention_dropout)
        ce_full = 0.
        all_ces = {}
        for ind, pred in enumerate(predictions):
            pred = channels_last_to_first(pred)
            cross_entropy = self.loss_fn(pred, with_dummies[:, ind])
            all_ces[f"ce_{ind}"] = cross_entropy
            ce_full = ce_full + cross_entropy
        # if you want accuracy, would also have to loop that
        #accuracies = {}
        #for k in self.accuracy_k:
        #    accuracies[f"top_{k}_accuracy"] = top_k_accuracy(predictions,
        #                                                     input_batch,
        #                                                     k,
        #                                                     sequence=True)
        self.log_metrics(tag, {"ce_full": ce_full} | all_ces)
        return ce_full

    @override
    def train(self,
              mode: bool = True):
        return_val = super().train(mode)
        self.model.vqvae.eval()
        return return_val
