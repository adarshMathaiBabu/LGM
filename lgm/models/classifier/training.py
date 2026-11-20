"""Classifier `LightningModule` implementation."""
from typing import Literal, override

from torch import nn

from lgm.models import TrainingModuleBase
from lgm.optimizers import OptimizationConfig
from lgm.types import DataBatchFloat, LabelBatch, ScalarFloat
from lgm.utils import top_k_accuracy
from .model import CNNClassifier


class ClassifierTrainingModule(TrainingModuleBase[CNNClassifier]):
    """Lightning module for classifiers.
    
    We minimize cross-entropy, and log accuracy (optionally top-k) as an additional metric. It is
    recommended to add a `ClassificationLogging` callback to get an impression of model certainty
    and correctness.
    """
    @override
    def __init__(self,
                 model: CNNClassifier,
                 optimization_config: OptimizationConfig,
                 top_k: int | list[int] = 1,
                 label_smoothing: float = 0.):
        """Configure the module.

        Parameters:
            model: `CNNClassifier` instance.
            optimization_config: See `TrainingModuleBase`.
            top_k: Top-k accuracy is computed as an additional metric besides cross-entropy; this
                controls the `k` used. By passing multiple values in a list, we compute one accuracy
                for each.
            label_smoothing: Pass positive float `< 1` to activate label smoothing.
        """
        super().__init__(model=model,
                         optimization_config=optimization_config)
        self.loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.top_k = [top_k] if isinstance(top_k, int) else top_k

    @override
    def core_step(self,
                  tag: Literal["train", "val", "test"],
                  batch: tuple[DataBatchFloat, LabelBatch],
                  batch_index: int) -> ScalarFloat:
        """Compute model outputs, cross-entropy loss and accuracy metrics.

        Parameters:
            See: `TrainingModuleBase`.

        Returns:
            Scalar cross-entropy for the batch.
        """
        input_batch, label_batch = batch
        logits = self(input_batch)
        cross_entropy = self.loss_fn(logits, label_batch)
        accuracies = {}
        for k in self.top_k:
            accuracies[f"top_{k}_accuracy"] = top_k_accuracy(logits, label_batch, k)

        self.log_metrics(tag,
                         {"cross_entropy": cross_entropy} | accuracies)
        return cross_entropy

    def generate(self,
                 n_samples: int,
                 **kwargs):
        raise NotImplementedError("generate() not sensible for classifiers.")
