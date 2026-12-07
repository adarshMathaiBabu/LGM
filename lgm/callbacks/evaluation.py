"""Callbacks to run typical generative evaluations during training."""
from pathlib import Path
from typing import override

from lightning import Callback, LightningModule, Trainer

from lgm.data import CodeDataModule
from lgm.evaluation import FeatureEvaluation, homemade_features, official_features


class GenerativeMetrics(Callback):
    """Regularly computes metrics based on features of generated samples.

    Specifically, this includes FID, Inception Score, and Precision/Recall along with the F-Score
    derived from them. You must have a checkpoint for a pretrained classifier for the dataset in
    question, or use the "official" `InceptionV3` model.
    """
    @override
    def __init__(self,
                 extractor_path: str | Path,
                 every_n_epochs: int,
                 batch_size: int | None = None,
                 n_samples: int | None = None,
                 p_r_f_k: int | None = 3,
                 inception_score: bool = False,
                 clip_output: tuple[float, float] | None = (0., 1.),
                 call_on_first: bool = True):
        """Configure the callback.
        
        Parameters:
            extractor_path: Path to checkpoint for the classifier model to use for feature
                extraction. Use `"official"` to load `InceptionV3` from `torchvision`.
            every_n_epochs: Run evaluation every so many epochs. Note that these metrics can be
                quite heavy computationally, especially for models doing iterative generation, such
                as diffusion models. As such, you probably don't want to run this too many times
                during training. In fact, for the aforementioned iterative models, you might want to
                NOT use this callback at all! Alternatively you could pass a significantly smaller
                `n_samples`, e.g. 1000 or so instead of the usual 10s of thousands.
            inception_score: Only if this is `True` will the Inception Score be included in the
                evaluation. Since this is a measure based on classification rather than generic
                feature extraction, it does not make sense for all datasets. For example, for face
                datasets like Flickr, you will most likely want to turn this off.
            call_on_first: If `True`, will evaluate at the end of the very first epoch. If `False`,
                the very first epoch will be skipped. Results after one epoch are often not that
                great anyway, and since this evaluation takes time, it may be better to skip if you
                are short on time. On the other hand, getting metrics for "bad" generations can be
                useful to ground the values achieved later on.
            Remaining: See `lgm.evaluation.FeatureEvaluation`.
        """
        super().__init__()
        self.every_n_epochs = every_n_epochs
        self.n_samples = n_samples
        self.call_on_first = call_on_first
        self.inception_score = inception_score
        if extractor_path == "official":
            feature_extractor, classifier_head = official_features()
        else:
            feature_extractor, classifier_head = homemade_features(extractor_path)
        if not inception_score:
            classifier_head = None
        self.evaluator = FeatureEvaluation(feature_extractor=feature_extractor,
                                           dataloader=None,
                                           batch_size=batch_size,
                                           p_r_f_k=p_r_f_k,
                                           classifier_head=classifier_head,
                                           clip_output=clip_output)

    @override
    def on_fit_start(self,
                     trainer: Trainer,
                     pl_module: LightningModule):
        """Called when fit begins. Make sure evaluator modules are on the correct device."""
        if self.inception_score:
            self.evaluator.classifier_head.to(pl_module.device)
        self.evaluator.feature_extractor.to(pl_module.device)

    @override
    def on_validation_epoch_end(self,
                                trainer: Trainer,
                                pl_module: LightningModule):
        """Called after each validation epoch. Perform the validation and log results."""
        epoch = trainer.current_epoch
        if ((trainer.sanity_checking
             or (epoch + 1) % self.every_n_epochs != 0)
            and not (self.call_on_first and epoch == 0)):
            return
        if not trainer.is_global_zero:
            return

        if self.evaluator.dataloader is None:
            if isinstance(trainer.datamodule, CodeDataModule):
                self.evaluator.inject_dataloader(trainer.datamodule.image_data.val_dataloader())
            else:
                self.evaluator.inject_dataloader(trainer.datamodule.val_dataloader())
        inversion = trainer.datamodule.normalizer.invert

        was_training = pl_module.training
        pl_module.eval()

        metrics = self.evaluator.evaluate(pl_module.generate, self.n_samples, inversion)
        pl_module.log_metrics("val", metrics)

        if was_training:
            pl_module.train()
